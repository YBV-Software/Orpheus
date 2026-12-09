//! Hardware-accelerated H.264 video encoding via browser WebCodecs `VideoEncoder`, with
//! automatic fallback to software `filmcraft-h264enc` when `VideoEncoder.isConfigSupported`
//! declines or is unavailable.
//!
//! `VideoEncoder` is asynchronous: `encode()` submits `VideoFrame`s to the browser's hardware
//! encoder and returns immediately; the `output(chunk, metadata)` callback pushes length-prefixed
//! AVCC packets and the `avcC` `decoderConfig.description` into a thread-local session table keyed
//! by a `Send` `u32` handle (matching the `VideoDecoder` bridge in `webcodecs.rs`).

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};

use filmcraft_export::{
    BitrateMode, ColorSignal, EncodedPacket, EncoderFrame, ExportError, ExportSettings, Format, H264Pass, H264Profile, Result, VideoEncoder,
};
use filmcraft_isobmff::{AvcConfig, SampleEntry};
use filmcraft_time::FrameRate;
use serde_json::json;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

use super::{call, ctor, get, obj};

/// Maximum frames queued inside `VideoEncoder` before `Exporter::step_batch` yields to let
/// hardware output drain and avoid piling up raw RGBA frames in memory.
const MAX_ENCODE_QUEUE: u32 = 8;

#[derive(Clone, Copy, Debug)]
struct Support {
    main: bool,
    baseline: bool,
    prefer_hardware: bool,
}

struct EncSession {
    encoder: JsValue,
    _on_output: Closure<dyn FnMut(JsValue, JsValue)>,
    _on_error: Closure<dyn FnMut(JsValue)>,
    avcc: Option<Vec<u8>>,
    packets: VecDeque<EncodedPacket>,
    error: Option<String>,
    flush_started: bool,
    flushing: bool,
    duration_units: u32,
}

thread_local! {
    static ENC_SUPPORT: Cell<Option<Support>> = const { Cell::new(None) };
    static ENC_SESSIONS: RefCell<HashMap<u32, EncSession>> = RefCell::new(HashMap::new());
    static NEXT_ENC_ID: Cell<u32> = const { Cell::new(1) };
}

fn js_error_string(e: &JsValue) -> String {
    if let Some(s) = e.as_string() {
        return s;
    }
    if let Some(m) = get(e, "message").as_string() {
        return m;
    }
    format!("{e:?}")
}

fn copy_js_buffer(v: &JsValue) -> Option<Vec<u8>> {
    if v.is_null() || v.is_undefined() {
        return None;
    }
    if let Ok(ab) = v.clone().dyn_into::<js_sys::ArrayBuffer>() {
        return Some(js_sys::Uint8Array::new(&ab).to_vec());
    }
    if let Ok(u8a) = v.clone().dyn_into::<js_sys::Uint8Array>() {
        return Some(u8a.to_vec());
    }
    if let Ok(buf) = get(v, "buffer").dyn_into::<js_sys::ArrayBuffer>() {
        let off = get(v, "byteOffset").as_f64().unwrap_or(0.0).max(0.0) as u32;
        let len = get(v, "byteLength").as_f64().unwrap_or(0.0).max(0.0) as u32;
        return Some(js_sys::Uint8Array::new_with_byte_offset_and_length(&buf, off, len).to_vec());
    }
    None
}

async fn check_config(ve: &js_sys::Function, codec: &str, hw: &str) -> bool {
    let avc = obj(&[("format", "avc".into())]);
    let cfg = obj(&[
        ("codec", codec.into()),
        ("width", 1280.into()),
        ("height", 720.into()),
        ("bitrate", 4_000_000.into()),
        ("framerate", 30.into()),
        ("hardwareAcceleration", hw.into()),
        ("avc", avc),
    ]);
    let Ok(p) = call(ve, "isConfigSupported", &[&cfg]).and_then(|p| p.dyn_into::<js_sys::Promise>()) else {
        return false;
    };
    matches!(JsFuture::from(p).await, Ok(r) if get(&r, "supported").as_bool() == Some(true))
}

/// Probe browser WebCodecs `VideoEncoder` H.264 support at startup.
pub async fn probe() {
    let Some(ve) = ctor("VideoEncoder") else {
        crate::set_info("webcodecsEncode", json!(false));
        return;
    };
    if ctor("VideoFrame").is_none() {
        crate::set_info("webcodecsEncode", json!(false));
        return;
    }
    if web_sys::window().and_then(|w| w.location().search().ok()).is_some_and(|s| s.contains("nowebcodecs")) {
        crate::set_info("webcodecsEncode", json!("disabled"));
        return;
    }
    let main_hw = check_config(&ve, "avc1.4D4028", "prefer-hardware").await || check_config(&ve, "avc1.4D401F", "prefer-hardware").await;
    let base_hw = check_config(&ve, "avc1.42E01E", "prefer-hardware").await;
    let support = if main_hw || base_hw {
        Some(Support { main: main_hw, baseline: base_hw, prefer_hardware: true })
    } else {
        let main_any = check_config(&ve, "avc1.4D4028", "no-preference").await || check_config(&ve, "avc1.4D401F", "no-preference").await;
        let base_any = check_config(&ve, "avc1.42E01E", "no-preference").await;
        (main_any || base_any).then_some(Support { main: main_any, baseline: base_any, prefer_hardware: false })
    };
    ENC_SUPPORT.with(|s| s.set(support));
    match support {
        Some(s) => crate::set_info(
            "webcodecsEncode",
            json!({ "avcMain": s.main, "avcBaseline": s.baseline, "preferHardware": s.prefer_hardware }),
        ),
        None => crate::set_info("webcodecsEncode", json!(false)),
    }
}

/// Register the WebCodecs H.264 encoder factory when the browser supports it.
pub fn install() {
    if ENC_SUPPORT.with(Cell::get).is_some() {
        filmcraft_export::register_encoder(h264_factory);
    }
}

fn pick_avc_level(width: u32, height: u32, fps: f64) -> u8 {
    let mbw = width.div_ceil(16) as u64;
    let mbh = height.div_ceil(16) as u64;
    let mb = mbw.saturating_mul(mbh);
    let mbps = (mb as f64 * fps.max(1.0)).ceil() as u64;
    if mb <= 1620 && mbps <= 40_500 {
        0x1E // Level 3.0
    } else if mb <= 3600 && mbps <= 108_000 {
        0x1F // Level 3.1
    } else if mb <= 8192 && mbps <= 245_760 {
        0x28 // Level 4.0
    } else if mb <= 8704 && mbps <= 522_240 {
        0x2A // Level 4.2
    } else if mb <= 36_864 && mbps <= 983_040 {
        0x33 // Level 5.1
    } else {
        0x34 // Level 5.2
    }
}

fn pick_codec_string(support: Support, profile: H264Profile, width: u32, height: u32, fps: f64) -> String {
    let level = pick_avc_level(width, height, fps);
    let use_baseline = profile == H264Profile::Baseline || !support.main;
    if use_baseline { format!("avc1.42E0{level:02X}") } else { format!("avc1.4D40{level:02X}") }
}

fn target_bitrate(width: u32, height: u32, fps: f64, s: &ExportSettings) -> u64 {
    match s.bitrate_mode {
        BitrateMode::Crf => {
            let pixels_per_sec = f64::from(width) * f64::from(height) * fps.max(1.0);
            let bpp = 0.12;
            (pixels_per_sec * bpp).clamp(1_000_000.0, 35_000_000.0) as u64
        }
        _ => (u64::from(s.bitrate_kbps.max(500)) * 1000).clamp(500_000, 50_000_000),
    }
}

/// VideoEncoder handle registered with `filmcraft-export`. Holds only `Send` metadata; JS handles
/// live in `ENC_SESSIONS`.
struct WebCodecsH264Encoder {
    id: u32,
    w: u32,
    h: u32,
    rate: FrameRate,
    keyint: u64,
    signal: ColorSignal,
}

impl WebCodecsH264Encoder {
    fn new(w: u32, h: u32, rate: FrameRate, s: &ExportSettings, support: Support) -> Result<Self> {
        let ve_ctor = ctor("VideoEncoder").ok_or_else(|| ExportError::Unsupported("WebCodecs VideoEncoder unavailable".into()))?;
        let id = NEXT_ENC_ID.with(|n| {
            let i = n.get();
            n.set(i.wrapping_add(1).max(1));
            i
        });
        let fps = (rate.num as f64 / rate.den.max(1) as f64).clamp(1.0, 240.0);
        let codec = pick_codec_string(support, s.h264_profile, w, h, fps);
        let bitrate = target_bitrate(w, h, fps, s);
        let keyint = u64::from(s.keyframe_distance.filter(|k| *k > 0).unwrap_or_else(|| (fps * 2.0).round().max(1.0) as u32));
        let duration_units = u32::try_from(rate.den.max(1)).unwrap_or(1);

        let on_output = Closure::<dyn FnMut(JsValue, JsValue)>::new(move |chunk: JsValue, metadata: JsValue| {
            let byte_len = get(&chunk, "byteLength").as_f64().unwrap_or(0.0).max(0.0) as u32;
            let key = get(&chunk, "type").as_string().as_deref() == Some("key");
            let mut avcc_out = None;
            if !metadata.is_null() && !metadata.is_undefined() {
                let dcfg = get(&metadata, "decoderConfig");
                if !dcfg.is_null() && !dcfg.is_undefined() {
                    let desc = get(&dcfg, "description");
                    avcc_out = copy_js_buffer(&desc);
                }
            }
            let js_buf = js_sys::Uint8Array::new_with_length(byte_len);
            if let Err(e) = call(&chunk, "copyTo", &[js_buf.as_ref()]) {
                ENC_SESSIONS.with(|ss| {
                    if let Some(sess) = ss.borrow_mut().get_mut(&id) {
                        sess.error = Some(format!("WebCodecs copyTo failed: {}", js_error_string(&e)));
                    }
                });
                crate::repaint();
                return;
            }
            let data = js_buf.to_vec();
            ENC_SESSIONS.with(|ss| {
                if let Some(sess) = ss.borrow_mut().get_mut(&id) {
                    if sess.avcc.is_none() && avcc_out.is_some() {
                        sess.avcc = avcc_out;
                    }
                    sess.packets.push_back(EncodedPacket { data, key, duration: sess.duration_units, composition_offset: 0 });
                }
            });
            crate::repaint();
        });

        let on_error = Closure::<dyn FnMut(JsValue)>::new(move |err: JsValue| {
            let msg = js_error_string(&err);
            log::warn!("WebCodecs VideoEncoder error: {msg}");
            ENC_SESSIONS.with(|ss| {
                if let Some(sess) = ss.borrow_mut().get_mut(&id) {
                    sess.error = Some(format!("WebCodecs VideoEncoder: {msg}"));
                    sess.flushing = false;
                }
            });
            crate::repaint();
        });

        let init = obj(&[("output", on_output.as_ref().clone()), ("error", on_error.as_ref().clone())]);
        let args = js_sys::Array::of1(&init);
        let encoder = js_sys::Reflect::construct(&ve_ctor, &args).map_err(|e| ExportError::Encode(format!("WebCodecs init: {}", js_error_string(&e))))?;

        let avc = obj(&[("format", "avc".into())]);
        let hw = if support.prefer_hardware { "prefer-hardware" } else { "no-preference" };
        let cfg = obj(&[
            ("codec", codec.as_str().into()),
            ("width", w.into()),
            ("height", h.into()),
            ("bitrate", (bitrate as f64).into()),
            ("framerate", fps.into()),
            ("hardwareAcceleration", hw.into()),
            ("latencyMode", "quality".into()),
            ("avc", avc),
        ]);
        if let Err(e) = call(&encoder, "configure", &[&cfg]) {
            let _ = call(&encoder, "close", &[]);
            return Err(ExportError::Encode(format!("WebCodecs configure ({codec} {w}x{h}): {}", js_error_string(&e))));
        }

        ENC_SESSIONS.with(|ss| {
            ss.borrow_mut().insert(
                id,
                EncSession {
                    encoder,
                    _on_output: on_output,
                    _on_error: on_error,
                    avcc: None,
                    packets: VecDeque::new(),
                    error: None,
                    flush_started: false,
                    flushing: false,
                    duration_units,
                },
            );
        });
        log::info!("WebCodecs H.264 encoder configured: {codec} {w}x{h} @ {fps:.2}fps, {} kbps ({hw})", bitrate / 1000);
        Ok(Self { id, w, h, rate, keyint, signal: s.signal })
    }
}

impl Drop for WebCodecsH264Encoder {
    fn drop(&mut self) {
        ENC_SESSIONS.with(|ss| {
            if let Some(sess) = ss.borrow_mut().remove(&self.id) {
                if get(&sess.encoder, "state").as_string().as_deref() != Some("closed") {
                    let _ = call(&sess.encoder, "close", &[]);
                }
            }
        });
    }
}

impl VideoEncoder for WebCodecsH264Encoder {
    fn sample_entry(&self) -> SampleEntry {
        let avcc_bytes = ENC_SESSIONS.with(|ss| ss.borrow().get(&self.id).and_then(|s| s.avcc.clone()));
        let cfg = avcc_bytes
            .as_deref()
            .and_then(|b| AvcConfig::parse(b).ok())
            .unwrap_or_else(|| AvcConfig::new(Vec::new(), Vec::new(), 4));
        let mut e = SampleEntry::avc(cfg, self.w as u16, self.h as u16);
        self.signal.apply_to(&mut e, false);
        e
    }

    fn timescale(&self) -> u32 {
        u32::try_from(self.rate.num.max(1)).unwrap_or(30)
    }

    fn encode(&mut self, f: &EncoderFrame) -> Result<Vec<EncodedPacket>> {
        let vf_ctor = ctor("VideoFrame").ok_or_else(|| ExportError::Encode("WebCodecs VideoFrame unavailable".into()))?;
        let encoder = ENC_SESSIONS.with(|ss| -> Result<JsValue> {
            let ss = ss.borrow();
            let sess = ss.get(&self.id).ok_or_else(|| ExportError::Encode("WebCodecs encoder session closed".into()))?;
            if let Some(err) = &sess.error {
                return Err(ExportError::Encode(err.clone()));
            }
            Ok(sess.encoder.clone())
        })?;

        let num = i128::from(self.rate.num.max(1));
        let den = i128::from(self.rate.den.max(1));
        let ts_us = (i128::from(f.index) * 1_000_000 * den / num) as f64;
        let dur_us = (1_000_000 * den / num).max(1) as f64;
        let rgba_js = js_sys::Uint8Array::from(f.rgba);
        let vf_init = obj(&[
            ("format", "RGBA".into()),
            ("codedWidth", f.width.into()),
            ("codedHeight", f.height.into()),
            ("timestamp", ts_us.into()),
            ("duration", dur_us.into()),
        ]);
        let vf_args = js_sys::Array::of2(rgba_js.as_ref(), &vf_init);
        let vf = js_sys::Reflect::construct(&vf_ctor, &vf_args)
            .map_err(|e| ExportError::Encode(format!("WebCodecs VideoFrame: {}", js_error_string(&e))))?;

        let key = f.index == 0 || (self.keyint > 0 && f.index % self.keyint == 0);
        let enc_opts = obj(&[("keyFrame", key.into())]);
        let res = call(&encoder, "encode", &[&vf, &enc_opts]);
        let _ = call(&vf, "close", &[]);
        res.map_err(|e| ExportError::Encode(format!("WebCodecs encode: {}", js_error_string(&e))))?;

        ENC_SESSIONS.with(|ss| {
            let mut ss = ss.borrow_mut();
            let sess = ss.get_mut(&self.id).ok_or_else(|| ExportError::Encode("WebCodecs encoder session closed".into()))?;
            if let Some(err) = &sess.error {
                return Err(ExportError::Encode(err.clone()));
            }
            Ok(sess.packets.drain(..).collect())
        })
    }

    fn flush(&mut self) -> Result<Vec<EncodedPacket>> {
        let mut promise_to_await: Option<js_sys::Promise> = None;
        let out = ENC_SESSIONS.with(|ss| -> Result<Vec<EncodedPacket>> {
            let mut ss = ss.borrow_mut();
            let sess = ss.get_mut(&self.id).ok_or_else(|| ExportError::Encode("WebCodecs encoder session closed".into()))?;
            if let Some(err) = &sess.error {
                return Err(ExportError::Encode(err.clone()));
            }
            if !sess.flush_started {
                sess.flush_started = true;
                sess.flushing = true;
                let p = call(&sess.encoder, "flush", &[])
                    .and_then(|v| v.dyn_into::<js_sys::Promise>())
                    .map_err(|e| ExportError::Encode(format!("WebCodecs flush: {}", js_error_string(&e))))?;
                promise_to_await = Some(p);
            }
            Ok(sess.packets.drain(..).collect())
        })?;
        if let Some(p) = promise_to_await {
            let id = self.id;
            wasm_bindgen_futures::spawn_local(async move {
                let r = JsFuture::from(p).await;
                ENC_SESSIONS.with(|ss| {
                    if let Some(sess) = ss.borrow_mut().get_mut(&id) {
                        sess.flushing = false;
                        if let Err(e) = r {
                            sess.error = Some(format!("WebCodecs flush failed: {}", js_error_string(&e)));
                        }
                    }
                });
                crate::repaint();
            });
        }
        Ok(out)
    }

    fn hardware(&self) -> Option<&'static str> {
        Some("WebCodecs")
    }

    fn is_ready(&self) -> bool {
        ENC_SESSIONS.with(|ss| ss.borrow().get(&self.id).is_some_and(|s| s.avcc.is_some()))
    }

    fn backpressure(&self) -> bool {
        ENC_SESSIONS.with(|ss| {
            ss.borrow().get(&self.id).is_some_and(|s| {
                if s.error.is_some() {
                    return false;
                }
                let q = get(&s.encoder, "encodeQueueSize").as_f64().unwrap_or(0.0) as u32;
                q >= MAX_ENCODE_QUEUE
            })
        })
    }

    fn is_flushing(&self) -> bool {
        ENC_SESSIONS.with(|ss| ss.borrow().get(&self.id).is_some_and(|s| s.flushing && s.error.is_none()))
    }
}

/// Registered with `filmcraft_export::register_encoder` ahead of the software H.264 encoder.
/// Returns `None` for unsupported formats/configs so `filmcraft-h264enc` takes over transparently.
pub fn h264_factory(format: Format, width: u32, height: u32, rate: FrameRate, settings: &ExportSettings) -> Option<Result<Box<dyn VideoEncoder>>> {
    if format != Format::H264 {
        return None;
    }
    if settings.format.is_mxf()
        || settings.h264_profile == H264Profile::High10
        || settings.signal.is_hdr()
        || !matches!(settings.h264_pass, H264Pass::Single)
        || width == 0
        || height == 0
        || (width & 1) != 0
        || (height & 1) != 0
    {
        return None;
    }
    let support = ENC_SUPPORT.with(Cell::get)?;
    match WebCodecsH264Encoder::new(width, height, rate, settings, support) {
        Ok(enc) => Some(Ok(Box::new(enc) as Box<dyn VideoEncoder>)),
        Err(e) => {
            log::warn!("WebCodecs H.264 unavailable for {width}x{height}, falling back to software encoder: {e}");
            None
        }
    }
}
