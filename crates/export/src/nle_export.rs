//! Native NLE Timeline Export: Premiere Pro / DaVinci Resolve FCP7 XML (`xmeml` v4),
//! VEGAS Pro CMX 3600 EDL (`.edl`), and companion `.srt` captions.
//!
//! Designed for streaming speed on massive 12-hour VOD timelines (5,000+ cuts in < 25 ms)
//! with exact UTF-8 percent-encoded `file://localhost/...` URLs and full XML escaping.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use filmcraft_project::{AudioChannels, ItemId, ItemKind, MediaRef, Project, Sequence, TrackItem};
use filmcraft_time::{FrameRate, TICKS_PER_SECOND, Tick};
use serde::{Deserialize, Serialize};

use crate::{ExportError, Result};

/// Summary returned after writing an NLE timeline export (`.xml` or `.edl`) and optional `.srt`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NleExportReport {
    pub path: String,
    pub srt_path: Option<String>,
    pub video_clips: usize,
    pub audio_clips: usize,
    pub events: usize,
    pub captions: usize,
}

/// Convert a filesystem path to a `file://localhost/...` URL with UTF-8 percent-encoding
/// for spaces, Cyrillic/non-ASCII characters, and reserved URI characters.
pub fn path_to_file_url(path: &str) -> String {
    let normalized = path.replace('\\', "/");
    let cleaned = if let Some(unc) = normalized.strip_prefix("//?/UNC/") {
        return format!("file://{}", percent_encode_url_path(unc));
    } else if let Some(local) = normalized.strip_prefix("//?/") {
        local
    } else {
        normalized.as_str()
    };

    if is_windows_drive_path(cleaned) {
        let (drive, rest) = cleaned.split_at(2);
        let mut out = String::with_capacity(19 + cleaned.len() * 2);
        out.push_str("file://localhost/");
        out.push_str(drive);
        push_percent_encoded_path(&mut out, rest);
        out
    } else if let Some(unc) = cleaned.strip_prefix("//") {
        let mut out = String::with_capacity(8 + unc.len() * 2);
        out.push_str("file://");
        push_percent_encoded_path(&mut out, unc);
        out
    } else if cleaned.starts_with('/') {
        let mut out = String::with_capacity(16 + cleaned.len() * 2);
        out.push_str("file://localhost");
        push_percent_encoded_path(&mut out, cleaned);
        out
    } else {
        let mut out = String::with_capacity(17 + cleaned.len() * 2);
        out.push_str("file://localhost/");
        push_percent_encoded_path(&mut out, cleaned);
        out
    }
}

fn is_windows_drive_path(p: &str) -> bool {
    let b = p.as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'/'
}

fn percent_encode_url_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    push_percent_encoded_path(&mut out, s);
    out
}

fn push_percent_encoded_path(out: &mut String, s: &str) {
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
}

/// Append XML-escaped text to `out` (`&`, `<`, `>`, `"`, `'`).
pub fn xml_escape(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
}

/// Return `(timebase, ntsc)` for FCP7 XML `<rate>` tags across standard frame rates.
pub fn xmeml_rate(rate: FrameRate) -> (u32, bool) {
    if rate.den == 1001 && rate.num > 0 {
        let tb = (rate.num / 1000).max(1) as u32;
        return (tb, true);
    }
    let fps = (rate.num as f64) / (rate.den.max(1) as f64);
    if rate.den != 1 && (fps - fps.round()).abs() > 0.01 {
        let ntsc_tb = (fps * 1.001).round();
        if ((ntsc_tb / 1.001) - fps).abs() < 0.02 && ntsc_tb >= 1.0 {
            return (ntsc_tb as u32, true);
        }
    }
    (fps.round().max(1.0) as u32, false)
}

/// Convert `Tick` to rounded integer frame count at `rate`.
pub fn ticks_to_frames(rate: FrameRate, tick: Tick) -> i64 {
    let num = i128::from(rate.num.max(1));
    let den = i128::from(rate.den.max(1)) * i128::from(TICKS_PER_SECOND);
    let prod = i128::from(tick.0) * num;
    let rounded = if prod >= 0 { (prod + den / 2) / den } else { (prod - den / 2) / den };
    rounded.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Format a `Tick` as SMPTE timecode `HH:MM:SS:FF` (or `HH:MM:SS;FF` for drop-frame).
pub fn write_edl_timecode(out: &mut String, rate: FrameRate, tick: Tick, drop_frame: bool) {
    let total_frames = ticks_to_frames(rate, tick).max(0) as u64;
    let (tb, ntsc) = xmeml_rate(rate);
    let fps = u64::from(tb.max(1));
    let is_df = drop_frame && ntsc && (fps == 30 || fps == 60);
    let adjusted = if is_df {
        let drop_frames = if fps == 60 { 4 } else { 2 };
        let frames_per_10min = fps * 600 - drop_frames * 9;
        let frames_per_min = fps * 60 - drop_frames;
        let d = total_frames / frames_per_10min;
        let m = total_frames % frames_per_10min;
        let extra = if m > drop_frames { drop_frames * ((m - drop_frames) / frames_per_min) } else { 0 };
        total_frames + drop_frames * 9 * d + extra
    } else {
        total_frames
    };
    let ff = adjusted % fps;
    let total_secs = adjusted / fps;
    let ss = total_secs % 60;
    let mm = (total_secs / 60) % 60;
    let hh = (total_secs / 3600) % 100;
    let sep = if is_df { ';' } else { ':' };
    let _ = write!(out, "{hh:02}:{mm:02}:{ss:02}{sep}{ff:02}");
}

/// Format a `Tick` as SubRip `HH:MM:SS,mmm`.
fn write_srt_time(out: &mut String, tick: Tick) {
    let ticks = tick.0.max(0) as u128;
    let tps = TICKS_PER_SECOND as u128;
    let ms = ((ticks * 1000 + tps / 2) / tps) as u64;
    let mmm = ms % 1000;
    let total_secs = ms / 1000;
    let ss = total_secs % 60;
    let mm = (total_secs / 60) % 60;
    let hh = total_secs / 3600;
    let _ = write!(out, "{hh:02}:{mm:02}:{ss:02},{mmm:03}");
}

/// Serialize sequence captions to SubRip (`.srt`). Returns `None` if there are no non-empty captions.
pub fn serialize_srt(seq: &Sequence) -> Option<(String, usize)> {
    let mut cues: Vec<(Tick, Tick, &str)> = Vec::new();
    for track in &seq.caption_tracks {
        for cap in &track.captions {
            let text = cap.text.trim();
            if !text.is_empty() && cap.duration.0 > 0 {
                cues.push((cap.start, cap.end(), text));
            }
        }
    }
    if cues.is_empty() {
        return None;
    }
    if seq.caption_tracks.len() > 1 {
        cues.sort_by_key(|c| (c.0, c.1));
    }
    let mut out = String::with_capacity(cues.len() * 64);
    for (idx, (start, end, text)) in cues.iter().enumerate() {
        let _ = writeln!(out, "{}", idx + 1);
        write_srt_time(&mut out, *start);
        out.push_str(" --> ");
        write_srt_time(&mut out, *end);
        out.push('\n');
        out.push_str(text);
        out.push_str("\n\n");
    }
    Some((out, cues.len()))
}

#[derive(Clone, Copy)]
struct LinkEntry {
    clip_id: u64,
    is_video: bool,
    track_index: usize,
    clip_index: usize,
}

fn source_out_tick(item: &TrackItem) -> Tick {
    let spd = item.speed.abs();
    let scaled_dur =
        if (spd - 1.0).abs() > 1e-4 && spd.is_finite() { ((item.duration.0 as f64) * spd).round().clamp(0.0, i64::MAX as f64) as i64 } else { item.duration.0 };
    Tick(item.source_in.0.saturating_add(scaled_dur))
}

fn media_file_info(project: &Project, item_id: ItemId) -> Option<(&str, &str, FrameRate, Tick, bool, bool, u32, u32)> {
    let pitem = project.item(item_id)?;
    let ItemKind::Media(mc) = &pitem.kind else {
        return None;
    };
    let MediaRef::File { path } = &mc.media else {
        return None;
    };
    let has_v = mc.info.video.is_some();
    let audio = mc.info.audio();
    let has_a = audio.is_some();
    let channels = audio.map_or(2, |a| a.channels.max(1));
    let sample_rate = audio.map_or(48_000, |a| a.sample_rate.max(8_000));
    Some((pitem.name.as_str(), path.as_str(), mc.frame_rate(), mc.duration(), has_v, has_a, channels, sample_rate))
}

fn write_rate_xml(out: &mut String, indent: &str, tb: u32, ntsc: bool) {
    let ntsc_str = if ntsc { "TRUE" } else { "FALSE" };
    let _ = writeln!(out, "{indent}<rate>");
    let _ = writeln!(out, "{indent}  <timebase>{tb}</timebase>");
    let _ = writeln!(out, "{indent}  <ntsc>{ntsc_str}</ntsc>");
    let _ = writeln!(out, "{indent}</rate>");
}

fn write_file_xml(out: &mut String, project: &Project, item: &TrackItem, emitted_files: &mut HashSet<ItemId>, seq_rate: FrameRate) {
    let Some((file_name, path, file_rate, file_dur, has_v, has_a, channels, sample_rate)) = media_file_info(project, item.item) else {
        return;
    };
    let id_num = item.item.0;
    if !emitted_files.insert(item.item) {
        let _ = writeln!(out, "          <file id=\"file-{id_num}\"/>");
        return;
    }
    let (ftb, fntsc) = xmeml_rate(file_rate);
    let dur_frames = ticks_to_frames(file_rate, file_dur).max(ticks_to_frames(seq_rate, item.source_in + item.duration));
    let url = path_to_file_url(path);

    let _ = writeln!(out, "          <file id=\"file-{id_num}\">");
    out.push_str("            <name>");
    xml_escape(out, file_name);
    out.push_str("</name>\n");
    out.push_str("            <pathurl>");
    xml_escape(out, &url);
    out.push_str("</pathurl>\n");
    write_rate_xml(out, "            ", ftb, fntsc);
    let _ = writeln!(out, "            <duration>{dur_frames}</duration>");
    out.push_str("            <media>\n");
    if has_v {
        out.push_str("              <video>\n");
        out.push_str("                <samplecharacteristics>\n");
        write_rate_xml(out, "                  ", ftb, fntsc);
        out.push_str("                </samplecharacteristics>\n");
        out.push_str("              </video>\n");
    }
    if has_a {
        let _ = writeln!(out, "              <audio>");
        let _ = writeln!(out, "                <samplecharacteristics>");
        let _ = writeln!(out, "                  <depth>16</depth>");
        let _ = writeln!(out, "                  <samplerate>{sample_rate}</samplerate>");
        let _ = writeln!(out, "                </samplecharacteristics>");
        let _ = writeln!(out, "                <channelcount>{channels}</channelcount>");
        let _ = writeln!(out, "              </audio>");
    }
    out.push_str("            </media>\n");
    out.push_str("          </file>\n");
}

fn write_links_xml(out: &mut String, links: &[LinkEntry]) {
    if links.len() < 2 {
        return;
    }
    for entry in links {
        let (prefix, mediatype) = if entry.is_video { ('v', "video") } else { ('a', "audio") };
        let _ = writeln!(
            out,
            "          <link>\n            <linkclipref>clipitem-{prefix}{}-{}</linkclipref>\n            <mediatype>{mediatype}</mediatype>\n            <trackindex>{}</trackindex>\n            <clipindex>{}</clipindex>\n          </link>",
            entry.track_index, entry.clip_id, entry.track_index, entry.clip_index
        );
    }
}

fn collect_link_groups(seq: &Sequence) -> HashMap<u64, [Option<LinkEntry>; 2]> {
    let total_links: usize = seq.video_tracks.iter().map(|t| t.items.len()).sum();
    let mut link_groups: HashMap<u64, [Option<LinkEntry>; 2]> = HashMap::with_capacity(total_links);
    for (ti, tr) in seq.video_tracks.iter().enumerate() {
        for (ci, item) in tr.items.iter().enumerate() {
            if let Some(lk) = item.link {
                let entry = LinkEntry { clip_id: item.id.0, is_video: true, track_index: ti + 1, clip_index: ci + 1 };
                link_groups.entry(lk).or_insert([None, None])[0] = Some(entry);
            }
        }
    }
    for (ti, tr) in seq.audio_tracks.iter().enumerate() {
        for (ci, item) in tr.items.iter().enumerate() {
            if let Some(lk) = item.link {
                let entry = LinkEntry { clip_id: item.id.0, is_video: false, track_index: ti + 1, clip_index: ci + 1 };
                let slot = link_groups.entry(lk).or_insert([None, None]);
                if slot[0].is_none() {
                    slot[0] = Some(entry);
                } else {
                    slot[1] = Some(entry);
                }
            }
        }
    }
    link_groups
}

struct XmlEmitCtx<'a> {
    project: &'a Project,
    rate: FrameRate,
    rate_xml: String,
    emitted_files: &'a mut HashSet<ItemId>,
    link_groups: &'a HashMap<u64, [Option<LinkEntry>; 2]>,
}

fn write_clipitem_common_xml(out: &mut String, ctx: &mut XmlEmitCtx<'_>, id_prefix: &str, track_num: usize, item: &TrackItem) {
    let start_f = ticks_to_frames(ctx.rate, item.start).max(0);
    let end_f = ticks_to_frames(ctx.rate, item.end()).max(start_f);
    let in_f = ticks_to_frames(ctx.rate, item.source_in).max(0);
    let out_f = ticks_to_frames(ctx.rate, source_out_tick(item)).max(in_f);
    let dur_f = (end_f - start_f).max(0);
    let _ = writeln!(out, "          <clipitem id=\"clipitem-{id_prefix}{track_num}-{}\">", item.id.0);
    out.push_str("            <name>");
    xml_escape(out, &item.name);
    out.push_str("</name>\n");
    let _ = writeln!(out, "            <enabled>{}</enabled>\n            <duration>{dur_f}</duration>", if item.enabled { "TRUE" } else { "FALSE" });
    out.push_str(&ctx.rate_xml);
    let _ = writeln!(out, "            <start>{start_f}</start>\n            <end>{end_f}</end>\n            <in>{in_f}</in>\n            <out>{out_f}</out>");
    write_file_xml(out, ctx.project, item, ctx.emitted_files, ctx.rate);
}

/// Serialize `seq_id` into Adobe Premiere Pro / DaVinci Resolve FCP7 XML (`xmeml` v4).
pub fn serialize_premiere_xml(project: &Project, seq_id: ItemId) -> Result<(String, usize, usize)> {
    let seq = project.sequence(seq_id).ok_or(ExportError::NoSequence)?;
    let seq_name = project.item(seq_id).map(|i| i.name.as_str()).unwrap_or("Sequence");
    let rate = seq.settings.frame_rate;
    let (tb, ntsc) = xmeml_rate(rate);
    let seq_dur_frames = ticks_to_frames(rate, seq.duration()).max(0);
    let total_clips: usize = seq.video_tracks.iter().map(|t| t.items.len()).sum::<usize>() + seq.audio_tracks.iter().map(|t| t.items.len()).sum::<usize>();
    let link_groups = collect_link_groups(seq);

    let mut out = String::with_capacity(2048 + total_clips * 768);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<!DOCTYPE xmeml>\n");
    out.push_str("<xmeml version=\"4\">\n");
    let _ = writeln!(out, "  <sequence id=\"sequence-{}\">", seq_id.0);
    out.push_str("    <name>");
    xml_escape(&mut out, seq_name);
    out.push_str("</name>\n");
    let _ = writeln!(out, "    <duration>{seq_dur_frames}</duration>");
    write_rate_xml(&mut out, "    ", tb, ntsc);
    out.push_str("    <timecode>\n");
    write_rate_xml(&mut out, "      ", tb, ntsc);
    let df_str = if seq.settings.drop_frame && ntsc { "DF" } else { "NDF" };
    out.push_str("      <string>00:00:00:00</string>\n");
    out.push_str("      <frame>0</frame>\n");
    let _ = writeln!(out, "      <displayformat>{df_str}</displayformat>");
    out.push_str("    </timecode>\n");
    out.push_str("    <media>\n");

    out.push_str("      <video>\n        <format>\n          <samplecharacteristics>\n");
    write_rate_xml(&mut out, "            ", tb, ntsc);
    let _ = writeln!(out, "            <width>{}</width>\n            <height>{}</height>", seq.settings.width, seq.settings.height);
    out.push_str("            <anamorphic>FALSE</anamorphic>\n            <pixelaspectratio>square</pixelaspectratio>\n            <fielddominance>none</fielddominance>\n          </samplecharacteristics>\n        </format>\n");

    let mut emitted_files: HashSet<ItemId> = HashSet::new();
    let mut rate_xml = String::with_capacity(96);
    write_rate_xml(&mut rate_xml, "            ", tb, ntsc);
    let mut ctx = XmlEmitCtx { project, rate, rate_xml, emitted_files: &mut emitted_files, link_groups: &link_groups };
    let mut video_count = 0usize;
    let mut audio_count = 0usize;

    for (ti, tr) in seq.video_tracks.iter().enumerate() {
        out.push_str("        <track>\n");
        let _ = writeln!(out, "          <enabled>{}</enabled>", if tr.enabled { "TRUE" } else { "FALSE" });
        let _ = writeln!(out, "          <locked>{}</locked>", if tr.locked { "TRUE" } else { "FALSE" });
        for item in &tr.items {
            video_count += 1;
            write_clipitem_common_xml(&mut out, &mut ctx, "v", ti + 1, item);
            if let Some(lk) = item.link
                && let Some([Some(a), Some(b)]) = ctx.link_groups.get(&lk)
            {
                write_links_xml(&mut out, &[*a, *b]);
            }
            out.push_str("          </clipitem>\n");
        }
        out.push_str("        </track>\n");
    }
    out.push_str("      </video>\n");

    let out_channels = match seq.settings.audio_master {
        AudioChannels::Mono => 1,
        AudioChannels::Stereo | AudioChannels::Adaptive => 2,
        AudioChannels::Surround51 => 6,
    };
    out.push_str("      <audio>\n");
    let _ = writeln!(out, "        <numOutputChannels>{out_channels}</numOutputChannels>");
    out.push_str("        <format>\n          <samplecharacteristics>\n            <depth>16</depth>\n");
    let _ = writeln!(out, "            <samplerate>{}</samplerate>", seq.settings.sample_rate.max(8_000));
    out.push_str("          </samplecharacteristics>\n        </format>\n");

    for (ti, tr) in seq.audio_tracks.iter().enumerate() {
        out.push_str("        <track>\n");
        let _ = writeln!(out, "          <enabled>{}</enabled>", if tr.enabled { "TRUE" } else { "FALSE" });
        let _ = writeln!(out, "          <locked>{}</locked>", if tr.locked { "TRUE" } else { "FALSE" });
        for item in &tr.items {
            audio_count += 1;
            write_clipitem_common_xml(&mut out, &mut ctx, "a", ti + 1, item);
            out.push_str("            <sourcetrack>\n              <mediatype>audio</mediatype>\n");
            let _ = writeln!(out, "              <trackindex>{}</trackindex>", ti + 1);
            out.push_str("            </sourcetrack>\n");
            if let Some(lk) = item.link
                && let Some([Some(a), Some(b)]) = ctx.link_groups.get(&lk)
            {
                write_links_xml(&mut out, &[*a, *b]);
            }
            out.push_str("          </clipitem>\n");
        }
        out.push_str("        </track>\n");
    }
    out.push_str("      </audio>\n    </media>\n  </sequence>\n</xmeml>\n");

    Ok((out, video_count, audio_count))
}

fn sanitize_edl_reel(name: &str) -> String {
    let mut out = String::with_capacity(8);
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_uppercase());
            if out.len() == 8 {
                break;
            }
        }
    }
    if out.is_empty() { "AX".to_string() } else { out }
}

fn write_edl_event(out: &mut String, event_num: usize, reel: &str, channel: &str, timing: (FrameRate, bool), item: &TrackItem, source_path: Option<&str>) {
    let (rate, drop_frame) = timing;
    let _ = write!(out, "{event_num:03}  {reel:<8} {channel:<5} C        ");
    write_edl_timecode(out, rate, item.source_in, drop_frame);
    out.push(' ');
    write_edl_timecode(out, rate, source_out_tick(item), drop_frame);
    out.push(' ');
    write_edl_timecode(out, rate, item.start, drop_frame);
    out.push(' ');
    write_edl_timecode(out, rate, item.end(), drop_frame);
    out.push('\n');
    let _ = writeln!(out, "* FROM CLIP NAME: {}", item.name);
    if let Some(p) = source_path {
        let _ = writeln!(out, "* SOURCE FILE: {p}");
    }
}

/// Serialize `seq_id` into VEGAS Pro CMX 3600 EDL format.
pub fn serialize_vegas_edl(project: &Project, seq_id: ItemId) -> Result<(String, usize)> {
    let seq = project.sequence(seq_id).ok_or(ExportError::NoSequence)?;
    let seq_name = project.item(seq_id).map(|i| i.name.as_str()).unwrap_or("Sequence");
    let rate = seq.settings.frame_rate;
    let (_, ntsc) = xmeml_rate(rate);
    let drop_frame = seq.settings.drop_frame && ntsc;
    let total_clips: usize = seq.video_tracks.iter().map(|t| t.items.len()).sum::<usize>() + seq.audio_tracks.iter().map(|t| t.items.len()).sum::<usize>();

    let mut linked_audio_ids: HashSet<u64> = HashSet::new();
    let mut audio_by_link: HashMap<u64, &TrackItem> = HashMap::new();
    for tr in &seq.audio_tracks {
        for item in &tr.items {
            if let Some(lk) = item.link {
                audio_by_link.entry(lk).or_insert(item);
            }
        }
    }

    let mut out = String::with_capacity(128 + total_clips * 180);
    let _ = writeln!(out, "TITLE: {seq_name}");
    let _ = writeln!(out, "FCM: {}", if drop_frame { "DROP FRAME" } else { "NON-DROP FRAME" });
    out.push('\n');

    let mut event_num = 0usize;
    for tr in &seq.video_tracks {
        for item in &tr.items {
            event_num += 1;
            let source_path = media_file_info(project, item.item).map(|(_, p, ..)| p);
            let reel = source_path
                .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
                .map(sanitize_edl_reel)
                .unwrap_or_else(|| sanitize_edl_reel(&item.name));

            let channel = if let Some(lk) = item.link
                && let Some(a_item) = audio_by_link.get(&lk)
            {
                linked_audio_ids.insert(a_item.id.0);
                if a_item.source_channels.len() == 1 { "A/V" } else { "AA/V" }
            } else {
                "V"
            };
            write_edl_event(&mut out, event_num, &reel, channel, (rate, drop_frame), item, source_path);
        }
    }

    for tr in &seq.audio_tracks {
        for item in &tr.items {
            if linked_audio_ids.contains(&item.id.0) {
                continue;
            }
            event_num += 1;
            let source_path = media_file_info(project, item.item).map(|(_, p, ..)| p);
            let reel = source_path
                .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
                .map(sanitize_edl_reel)
                .unwrap_or_else(|| sanitize_edl_reel(&item.name));
            let channel = if item.source_channels.len() == 1 { "A" } else { "AA" };
            write_edl_event(&mut out, event_num, &reel, channel, (rate, drop_frame), item, source_path);
        }
    }

    Ok((out, event_num))
}

/// Companion `.srt` path written next to an exported `.xml` or `.edl` file.
pub fn companion_srt_path(base_path: &Path) -> PathBuf {
    base_path.with_extension("srt")
}

/// Write Premiere Pro / DaVinci Resolve `.xml` (and companion `.srt` if captions exist) to `path`.
pub fn write_premiere_xml(project: &Project, seq_id: ItemId, path: &Path) -> Result<NleExportReport> {
    let seq = project.sequence(seq_id).ok_or(ExportError::NoSequence)?;
    let (xml, video_clips, audio_clips) = serialize_premiere_xml(project, seq_id)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| ExportError::Io(format!("{}: {e}", dir.display())))?;
    }
    std::fs::write(path, xml.as_bytes()).map_err(|e| ExportError::Io(format!("{}: {e}", path.display())))?;

    let (srt_path, captions) = if let Some((srt, cap_count)) = serialize_srt(seq) {
        let sp = companion_srt_path(path);
        std::fs::write(&sp, srt.as_bytes()).map_err(|e| ExportError::Io(format!("{}: {e}", sp.display())))?;
        (Some(sp.to_string_lossy().into_owned()), cap_count)
    } else {
        (None, 0)
    };

    Ok(NleExportReport { path: path.to_string_lossy().into_owned(), srt_path, video_clips, audio_clips, events: video_clips + audio_clips, captions })
}

/// Write VEGAS Pro CMX 3600 `.edl` (and companion `.srt` if captions exist) to `path`.
pub fn write_vegas_edl(project: &Project, seq_id: ItemId, path: &Path) -> Result<NleExportReport> {
    let seq = project.sequence(seq_id).ok_or(ExportError::NoSequence)?;
    let (edl, events) = serialize_vegas_edl(project, seq_id)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| ExportError::Io(format!("{}: {e}", dir.display())))?;
    }
    std::fs::write(path, edl.as_bytes()).map_err(|e| ExportError::Io(format!("{}: {e}", path.display())))?;

    let (srt_path, captions) = if let Some((srt, cap_count)) = serialize_srt(seq) {
        let sp = companion_srt_path(path);
        std::fs::write(&sp, srt.as_bytes()).map_err(|e| ExportError::Io(format!("{}: {e}", sp.display())))?;
        (Some(sp.to_string_lossy().into_owned()), cap_count)
    } else {
        (None, 0)
    };

    Ok(NleExportReport { path: path.to_string_lossy().into_owned(), srt_path, video_clips: 0, audio_clips: 0, events, captions })
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_color::ColorInfo;
    use filmcraft_media::{AudioStreamInfo, MediaInfo, MediaKind, VideoStreamInfo};
    use filmcraft_project::{Caption, CaptionFormat, CaptionTrack, ClipId, Label, MediaClip, ProjectItem, SequenceSettings, TrackId};

    fn make_media_item(id: u64, name: &str, path: &str, rate: FrameRate, dur_secs: f64) -> ProjectItem {
        let dur = Tick::from_seconds_f64(dur_secs);
        let info = MediaInfo {
            name: name.to_string(),
            kind: MediaKind::Movie,
            duration: dur,
            video: Some(VideoStreamInfo {
                width: 1920,
                height: 1080,
                frame_rate: rate,
                par: (1, 1),
                codec: "h264".into(),
                pixel_format: "yuv420p".into(),
                color: ColorInfo::default(),
                has_alpha: false,
                bitrate: None,
                hdr: None,
                color_assumed: None,
            }),
            audio_streams: vec![AudioStreamInfo { sample_rate: 48_000, channels: 2, codec: "aac".into(), bits_per_sample: None }],
            container: "mp4".into(),
            start_timecode: None,
            file_size: None,
        };
        ProjectItem {
            id: ItemId(id),
            name: name.to_string(),
            label: Label::Blue,
            custom_label_color: None,
            kind: ItemKind::Media(Box::new(MediaClip {
                media: MediaRef::File { path: path.to_string() },
                info,
                interpret: Default::default(),
                mark_in: None,
                mark_out: None,
                markers: Vec::new(),
                offline: false,
                proxy: None,
                identity: None,
            })),
            metadata: Default::default(),
            created: 0,
            split: Default::default(),
        }
    }

    fn make_track_item(id: u64, item_id: u64, name: &str, start_s: f64, dur_s: f64, src_in_s: f64, link: Option<u64>) -> TrackItem {
        TrackItem {
            id: ClipId(id),
            item: ItemId(item_id),
            name: name.to_string(),
            label: Label::Blue,
            custom_label_color: None,
            start: Tick::from_seconds_f64(start_s),
            duration: Tick::from_seconds_f64(dur_s),
            source_in: Tick::from_seconds_f64(src_in_s),
            speed: 1.0,
            reverse: false,
            enabled: true,
            link,
            group: None,
            effects: Vec::new(),
            markers: Vec::new(),
            gain_db: 0.0,
            frame_hold: None,
            scale_to_frame: false,
            essential: None,
            multicam: None,
            time_interpolation: Default::default(),
            maintain_pitch: false,
            hold_filters: false,
            field_options: None,
            source_channels: Vec::new(),
            audio_stream: 0,
            graphic: None,
        }
    }

    #[test]
    fn path_url_encodes_spaces_and_cyrillic_utf8() {
        let win_url = path_to_file_url(r"C:\Users\янис\Videos\Стрим 1 & 2.mp4");
        assert_eq!(win_url, "file://localhost/C:/Users/%D1%8F%D0%BD%D0%B8%D1%81/Videos/%D0%A1%D1%82%D1%80%D0%B8%D0%BC%201%20%26%202.mp4");
        let unc_url = path_to_file_url(r"\\nas\vods\clip #1.mkv");
        assert_eq!(unc_url, "file://nas/vods/clip%20%231.mkv");
    }

    #[test]
    fn xml_escapes_special_characters_and_validates_frame_rates() {
        assert_eq!(xmeml_rate(FrameRate::FPS_23_976), (24, true));
        assert_eq!(xmeml_rate(FrameRate::FPS_24), (24, false));
        assert_eq!(xmeml_rate(FrameRate::FPS_25), (25, false));
        assert_eq!(xmeml_rate(FrameRate::FPS_29_97), (30, true));
        assert_eq!(xmeml_rate(FrameRate::FPS_30), (30, false));
        assert_eq!(xmeml_rate(FrameRate::FPS_50), (50, false));
        assert_eq!(xmeml_rate(FrameRate::FPS_59_94), (60, true));
        assert_eq!(xmeml_rate(FrameRate::FPS_60), (60, false));

        for (rate, exp_tb, exp_ntsc, exp_1s_frames) in
            [(FrameRate::FPS_30, 30, "FALSE", 30), (FrameRate::FPS_60, 60, "FALSE", 60), (FrameRate::FPS_59_94, 60, "TRUE", 60)]
        {
            let mut project = Project::new("Test");
            let media = make_media_item(1, "VOD & <Cut>", r"C:\VODs\Стрим 2026\clip & 1.mp4", rate, 120.0);
            project.items.insert(ItemId(1), media);

            let mut settings = SequenceSettings { frame_rate: rate, ..Default::default() };
            settings.width = 1920;
            settings.height = 1080;
            let seq_id = project.new_sequence("Stream <1> & \"Best\"", settings, 1, 1, None);
            let seq = project.sequence_mut(seq_id).unwrap();
            seq.video_tracks[0].items.push(make_track_item(10, 1, "Clip <A> & 'B'", 1.0, 2.0, 5.0, Some(99)));
            seq.audio_tracks[0].items.push(make_track_item(11, 1, "Clip <A> & 'B'", 1.0, 2.0, 5.0, Some(99)));

            let (xml, vc, ac) = serialize_premiere_xml(&project, seq_id).unwrap();
            assert_eq!((vc, ac), (1, 1));
            assert!(xml.contains("<xmeml version=\"4\">"));
            assert!(xml.contains(&format!("<timebase>{exp_tb}</timebase>")));
            assert!(xml.contains(&format!("<ntsc>{exp_ntsc}</ntsc>")));
            assert!(xml.contains("<name>Stream &lt;1&gt; &amp; &quot;Best&quot;</name>"));
            assert!(xml.contains("<name>Clip &lt;A&gt; &amp; &apos;B&apos;</name>"));
            assert!(xml.contains("file://localhost/C:/VODs/%D0%A1%D1%82%D1%80%D0%B8%D0%BC%202026/clip%20%26%201.mp4"));
            assert!(xml.contains(&format!("<start>{exp_1s_frames}</start>")));
            assert!(xml.contains(&format!("<end>{}</end>", exp_1s_frames * 3)));
            assert!(xml.contains(&format!("<in>{}</in>", exp_1s_frames * 5)));
            assert!(xml.contains(&format!("<out>{}</out>", exp_1s_frames * 7)));
            assert!(xml.contains("<linkclipref>clipitem-v1-10</linkclipref>"));
            assert!(xml.contains("<linkclipref>clipitem-a1-11</linkclipref>"));
        }
    }

    #[test]
    fn vegas_edl_formats_cmx3600_events_with_source_file_relink() {
        let mut project = Project::new("EDLTest");
        let media = make_media_item(1, "StreamVod", r"D:\Recordings\obs_vod.mkv", FrameRate::FPS_60, 60.0);
        project.items.insert(ItemId(1), media);

        let settings = SequenceSettings { frame_rate: FrameRate::FPS_60, ..Default::default() };
        let seq_id = project.new_sequence("Highlights", settings, 1, 1, None);
        let seq = project.sequence_mut(seq_id).unwrap();
        seq.video_tracks[0].items.push(make_track_item(10, 1, "Highlight 1", 0.0, 2.5, 10.0, Some(7)));
        seq.audio_tracks[0].items.push(make_track_item(11, 1, "Highlight 1", 0.0, 2.5, 10.0, Some(7)));

        let (edl, events) = serialize_vegas_edl(&project, seq_id).unwrap();
        assert_eq!(events, 1);
        assert!(edl.contains("TITLE: Highlights"));
        assert!(edl.contains("FCM: NON-DROP FRAME"));
        assert!(edl.contains("001  OBS_VOD  AA/V  C        00:00:10:00 00:00:12:30 00:00:00:00 00:00:02:30"));
        assert!(edl.contains("* FROM CLIP NAME: Highlight 1"));
        assert!(edl.contains(r"* SOURCE FILE: D:\Recordings\obs_vod.mkv"));
    }

    #[test]
    fn writes_companion_srt_alongside_xml_and_edl() {
        let dir = std::env::temp_dir().join(format!("orpheus_nle_export_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut project = Project::new("SubsTest");
        let media = make_media_item(1, "Clip", r"C:\clip.mp4", FrameRate::FPS_30, 10.0);
        project.items.insert(ItemId(1), media);

        let seq_id = project.new_sequence("SubSeq", SequenceSettings::default(), 1, 1, None);
        let seq = project.sequence_mut(seq_id).unwrap();
        seq.video_tracks[0].items.push(make_track_item(10, 1, "Clip", 0.0, 4.0, 0.0, None));
        let mut cap_track = CaptionTrack::new(TrackId(50), "C1".into(), CaptionFormat::Subtitle);
        cap_track.captions.push(Caption {
            id: ClipId(51),
            start: Tick::from_seconds_f64(1.0),
            duration: Tick::from_seconds_f64(2.5),
            text: "Здравейте, чат!".into(),
            speaker: None,
            cue_id: None,
            settings: String::new(),
        });
        seq.caption_tracks.push(cap_track);

        let xml_path = dir.join("timeline.xml");
        let xml_rep = write_premiere_xml(&project, seq_id, &xml_path).unwrap();
        assert!(xml_path.is_file());
        let expected_srt = dir.join("timeline.srt");
        assert_eq!(xml_rep.srt_path.as_deref(), Some(expected_srt.to_string_lossy().as_ref()));
        assert_eq!(xml_rep.captions, 1);
        let srt_text = std::fs::read_to_string(&expected_srt).unwrap();
        assert!(srt_text.contains("00:00:01,000 --> 00:00:03,500"));
        assert!(srt_text.contains("Здравейте, чат!"));

        let edl_path = dir.join("vegas.edl");
        let edl_rep = write_vegas_edl(&project, seq_id, &edl_path).unwrap();
        assert!(edl_path.is_file());
        assert_eq!(edl_rep.captions, 1);
        assert!(dir.join("vegas.srt").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exports_5000_cut_12h_vod_under_25ms() {
        let mut project = Project::new("12hVOD");
        let media = make_media_item(1, "12h_VOD", r"D:\VODs\12h_stream.mp4", FrameRate::FPS_60, 43_200.0);
        project.items.insert(ItemId(1), media);

        let settings = SequenceSettings { frame_rate: FrameRate::FPS_60, ..Default::default() };
        let seq_id = project.new_sequence("12h Stream Cut", settings, 1, 1, None);
        let seq = project.sequence_mut(seq_id).unwrap();
        for i in 0..5_000u64 {
            let start = (i as f64) * 5.0;
            let src_in = (i as f64) * 8.0;
            let link = 100_000 + i;
            seq.video_tracks[0].items.push(make_track_item(1_000 + i * 2, 1, "VOD Cut", start, 4.5, src_in, Some(link)));
            seq.audio_tracks[0].items.push(make_track_item(1_001 + i * 2, 1, "VOD Cut", start, 4.5, src_in, Some(link)));
        }

        let t_xml = std::time::Instant::now();
        let (xml, vc, ac) = serialize_premiere_xml(&project, seq_id).unwrap();
        let xml_ms = t_xml.elapsed().as_secs_f64() * 1000.0;
        assert_eq!((vc, ac), (5_000, 5_000));
        assert!(xml.contains("<file id=\"file-1\">"));
        assert!(xml.contains("<file id=\"file-1\"/>"));
        assert!(xml_ms < 25.0, "5,000-cut XML export took {xml_ms:.2} ms (limit < 25 ms)");

        let t_edl = std::time::Instant::now();
        let (edl, events) = serialize_vegas_edl(&project, seq_id).unwrap();
        let edl_ms = t_edl.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(events, 5_000);
        assert!(edl.contains("5000  12H_STRE AA/V"));
        assert!(edl_ms < 25.0, "5,000-cut EDL export took {edl_ms:.2} ms (limit < 25 ms)");
    }
}
