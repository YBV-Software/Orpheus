//! Local AI Video Generation (`Wan 2.2 TI2V-5B`) managed sidecar runtime, hardware profiler,
//! dynamic render-time estimator, smart prompt enhancer, and timeline commands.
//!
//! Commands:
//! - `ai.videoGenStatus` — hardware compatibility assessment, lifecycle state, and runtime paths
//! - `ai.videoGenDownload` — provisions portable Python/Wan2GP runner + quantized Wan 2.2 TI2V-5B
//!   weights on demand into `<data_dir>/ai-video/` (`%LOCALAPPDATA%\Orpheus\ai-video\` on Windows)
//! - `ai.videoGenGenerate` — generates Text-to-Video or Image-to-Video `.mp4` on a background worker
//!   (via managed local sidecar or optional custom Wan2GP/ComfyUI HTTP endpoint)
//! - `ai.videoGenCapturePlayhead` — renders the current timeline playhead frame to a temp PNG for I2V
//! - `ai.videoGenInsertAtPlayhead` — imports a generated `.mp4` and places it at the active playhead
//! - `ai.videoGenEnhancePrompt` — enhances a prompt via local LLM (if configured) or deterministic Rust
//! - `ai.videoGenTestEndpoint` — verifies connectivity to an optional custom local Wan2GP/ComfyUI URL

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use filmcraft_export::{Progress, Report};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, has_seq, str_p};
use crate::subtitles::{GpuAdapterInfo, compact_gpu_name, detect_primary_gpu, host_cpu_cores, next_job_id};
use crate::{EngineError, Job, Result, Session};

/// Approximate total download footprint for portable runtime + Wan 2.2 TI2V-5B + built-in LoRA skills (~12.4 GiB).
pub const MODEL_APPROX_TOTAL_BYTES: u64 = 13_314_398_618;
/// Human-readable download size label shown on the provisioning button.
pub const MODEL_APPROX_SIZE_LABEL: &str = "~12.4 GB";
/// Default local Wan2GP / Gradio endpoint URL.
pub const DEFAULT_CUSTOM_ENDPOINT: &str = "http://127.0.0.1:7860";
/// Default inference step count (Balanced).
pub const DEFAULT_STEPS: u32 = 25;
/// Minimum allowed inference steps (Fast / Turbo LoRA uses 6 steps).
pub const MIN_STEPS: u32 = 4;
/// Maximum allowed inference steps in the UI slider.
pub const MAX_STEPS: u32 = 30;
/// Optimized default negative prompt tailored for Wan 2.2 at 480p–720p.
pub const DEFAULT_NEGATIVE_PROMPT: &str =
    "blurry, extra legs, deformed anatomy, distorted hands, fast erratic motion, watermark, unreadable text";

/// Thresholds in MiB (accounting for DXGI/driver reserved VRAM rounding on real 8/12/16 GB cards).
const VRAM_8GB_MB: u64 = 7_600;
const VRAM_12GB_MB: u64 = 11_500;
const VRAM_16GB_MB: u64 = 15_500;
const VRAM_OFFLOAD_LIMIT_MB: u64 = 12_800;
const RAM_24GB_MB: u64 = 23_500;

/// Baseline frame dimensions and frame count for the render-time estimator.
const BASELINE_PIXELS: f64 = 832.0 * 480.0;
const BASELINE_FRAMES: f64 = 81.0;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------------------
// 1. Hardware Detection & Readiness Classification
// ---------------------------------------------------------------------------

/// Detected GPU vendor used for compute backend selection and render-time estimation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other,
    #[default]
    None,
}

impl GpuVendor {
    /// Infer vendor from a DXGI / adapter name string.
    pub fn from_adapter_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return Self::None;
        }
        if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("rtx") || lower.contains("gtx") || lower.contains("quadro") {
            Self::Nvidia
        } else if lower.contains("amd") || lower.contains("radeon") || lower.contains(" rx ") || lower.starts_with("rx ") || lower.contains("firepro") {
            Self::Amd
        } else if lower.contains("intel") || lower.contains("arc ") || lower.contains("iris") || lower.contains("uhd") {
            Self::Intel
        } else if lower.contains("apple") {
            Self::Apple
        } else {
            Self::Other
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Apple => "Apple",
            Self::Other => "GPU",
            Self::None => "CPU",
        }
    }
}

/// Execution backend automatically configured in `<data_dir>/ai-video/config.json`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ComputeBackend {
    Cuda,
    DirectMl,
    Rocm,
    #[default]
    Cpu,
}

impl ComputeBackend {
    pub fn as_id(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::DirectMl => "directml",
            Self::Rocm => "rocm",
            Self::Cpu => "cpu",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::DirectMl => "DirectML",
            Self::Rocm => "ROCm",
            Self::Cpu => "CPU",
        }
    }
}

/// Hardware compatibility rating displayed as a Green / Yellow / Red badge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HardwareCompatibility {
    /// Green: NVIDIA >= 12 GB VRAM (CUDA) or AMD >= 16 GB VRAM (ROCm/DirectML).
    Optimal,
    /// Yellow: AMD 8–12 GB VRAM (DirectML + >= 24 GB RAM) or NVIDIA 8 GB VRAM with offload.
    Supported,
    /// Red: < 8 GB VRAM, insufficient offload RAM, or CPU-only fallback.
    Unsupported,
}

impl HardwareCompatibility {
    pub fn as_id(self) -> &'static str {
        match self {
            Self::Optimal => "optimal",
            Self::Supported => "supported",
            Self::Unsupported => "unsupported",
        }
    }

    pub fn badge_word(self) -> &'static str {
        match self {
            Self::Optimal => "Optimal",
            Self::Supported => "Supported",
            Self::Unsupported => "Unsupported",
        }
    }
}

/// Hardware profile describing GPU vendor, VRAM, system RAM, and CPU threads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuProfile {
    pub vendor: GpuVendor,
    pub name: Option<String>,
    pub vram_mb: u64,
    pub system_ram_mb: u64,
    pub is_discrete: bool,
    pub cpu_cores: usize,
}

impl GpuProfile {
    /// Construct a [`GpuProfile`] from the platform GPU adapter metadata, RAM, and CPU count.
    pub fn from_adapter(gpu: Option<&GpuAdapterInfo>, system_ram_mb: u64, cpu_cores: usize) -> Self {
        match gpu {
            Some(g) => {
                let vendor = GpuVendor::from_adapter_name(&g.name);
                let compact = compact_gpu_name(&g.name);
                let name = if compact.is_empty() { Some(g.name.clone()) } else { Some(compact) };
                Self {
                    vendor,
                    name,
                    vram_mb: g.dedicated_vram_mb,
                    system_ram_mb,
                    is_discrete: g.is_discrete,
                    cpu_cores: cpu_cores.max(1),
                }
            }
            None => Self {
                vendor: GpuVendor::None,
                name: None,
                vram_mb: 0,
                system_ram_mb,
                is_discrete: false,
                cpu_cores: cpu_cores.max(1),
            },
        }
    }

    /// Detect the current host's GPU, VRAM, system RAM, and CPU threads via registered platform probes.
    pub fn detect() -> Self {
        let gpu = detect_primary_gpu();
        let ram_mb = crate::ai_models::detect_system_ram_mb();
        let cores = host_cpu_cores();
        Self::from_adapter(gpu.as_ref(), ram_mb, cores)
    }

    pub fn vram_gb(&self) -> f64 {
        self.vram_mb as f64 / 1024.0
    }

    pub fn system_ram_gb(&self) -> f64 {
        self.system_ram_mb as f64 / 1024.0
    }
}

/// Full hardware classification result shown in the AI Video Gen status header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareAssessment {
    pub profile: GpuProfile,
    pub compatibility: HardwareCompatibility,
    pub backend: ComputeBackend,
    pub offload_enabled: bool,
    pub badge_label: String,
    pub sub_label: Option<String>,
    pub detail_tooltip: String,
}

fn amd_backend() -> ComputeBackend {
    if cfg!(target_os = "linux") { ComputeBackend::Rocm } else { ComputeBackend::DirectMl }
}

/// Classify a [`GpuProfile`] into `Optimal` (Green), `Supported` (Yellow), or `Unsupported` (Red),
/// resolving the recommended compute backend and whether CPU/RAM memory offload should be enabled.
pub fn classify_hardware(profile: &GpuProfile) -> HardwareAssessment {
    let gpu_desc = match &profile.name {
        Some(n) if profile.vram_mb > 0 => format!("{n} ({:.1} GB VRAM)", profile.vram_gb()),
        Some(n) => n.clone(),
        None => "CPU-only (no discrete GPU)".to_string(),
    };
    let ram_gb = profile.system_ram_gb();

    if profile.is_discrete && profile.vendor == GpuVendor::Nvidia && profile.vram_mb >= VRAM_12GB_MB {
        let offload = profile.vram_mb <= VRAM_OFFLOAD_LIMIT_MB;
        let detail = if offload {
            format!("{gpu_desc} · {ram_gb:.0} GB RAM · NVIDIA CUDA with lightweight offload (~1–3 min per 5s clip).")
        } else {
            format!("{gpu_desc} · {ram_gb:.0} GB RAM · Full NVIDIA CUDA acceleration (~1 min per 5s clip).")
        };
        return HardwareAssessment {
            profile: profile.clone(),
            compatibility: HardwareCompatibility::Optimal,
            backend: ComputeBackend::Cuda,
            offload_enabled: offload,
            badge_label: "Optimal · CUDA".into(),
            sub_label: None,
            detail_tooltip: detail,
        };
    }

    if profile.is_discrete && profile.vendor == GpuVendor::Amd && profile.vram_mb >= VRAM_16GB_MB {
        let backend = amd_backend();
        return HardwareAssessment {
            profile: profile.clone(),
            compatibility: HardwareCompatibility::Optimal,
            backend,
            offload_enabled: false,
            badge_label: format!("Optimal · {}", backend.label()),
            sub_label: None,
            detail_tooltip: format!("{gpu_desc} · {ram_gb:.0} GB RAM · High-VRAM AMD {} acceleration ready.", backend.label()),
        };
    }

    if profile.is_discrete && profile.vendor == GpuVendor::Amd && profile.vram_mb >= VRAM_8GB_MB && profile.system_ram_mb >= RAM_24GB_MB {
        let backend = amd_backend();
        return HardwareAssessment {
            profile: profile.clone(),
            compatibility: HardwareCompatibility::Supported,
            backend,
            offload_enabled: true,
            badge_label: format!("Supported · {}", backend.label()),
            sub_label: Some("CPU/RAM offload active — renders take ~10–20 min".into()),
            detail_tooltip: format!(
                "{gpu_desc} · {ram_gb:.0} GB RAM · {} with CPU/RAM offload is active. Expect ~10–20 min per 5s 832×480 render.",
                backend.label()
            ),
        };
    }

    if profile.is_discrete && profile.vendor == GpuVendor::Nvidia && profile.vram_mb >= VRAM_8GB_MB {
        return HardwareAssessment {
            profile: profile.clone(),
            compatibility: HardwareCompatibility::Supported,
            backend: ComputeBackend::Cuda,
            offload_enabled: true,
            badge_label: "Supported · CUDA Offload".into(),
            sub_label: Some("CPU/RAM offload active — renders take ~10–20 min at higher res".into()),
            detail_tooltip: format!(
                "{gpu_desc} · {ram_gb:.0} GB RAM · CUDA with CPU/RAM offload is active for 8 GB VRAM. Renders take longer than 12+ GB cards (~3–15 min)."
            ),
        };
    }

    if profile.is_discrete && profile.vram_mb >= VRAM_8GB_MB && profile.system_ram_mb >= RAM_24GB_MB {
        return HardwareAssessment {
            profile: profile.clone(),
            compatibility: HardwareCompatibility::Supported,
            backend: ComputeBackend::DirectMl,
            offload_enabled: true,
            badge_label: "Supported · DirectML".into(),
            sub_label: Some("CPU/RAM offload active — renders take ~10–20 min".into()),
            detail_tooltip: format!("{gpu_desc} · {ram_gb:.0} GB RAM · DirectML with CPU/RAM offload active (~10–20 min per render)."),
        };
    }

    let reason = if profile.is_discrete && profile.vendor == GpuVendor::Amd && profile.vram_mb >= VRAM_8GB_MB {
        format!("{gpu_desc} · {ram_gb:.0} GB RAM · AMD 8–12 GB DirectML offload requires at least 24 GB system RAM (or connect a custom remote/local server).")
    } else if profile.vram_mb > 0 && profile.vram_mb < VRAM_8GB_MB {
        format!("{gpu_desc} · Less than 8 GB VRAM detected. Local Wan 2.2 rendering requires >= 8 GB VRAM, or connect a Custom Local Endpoint.")
    } else {
        format!("{gpu_desc} · No discrete 8+ GB GPU detected. CPU fallback is very slow (~100 min); consider using a Custom Local Endpoint.")
    };

    HardwareAssessment {
        profile: profile.clone(),
        compatibility: HardwareCompatibility::Unsupported,
        backend: ComputeBackend::Cpu,
        offload_enabled: true,
        badge_label: "Unsupported · CPU".into(),
        sub_label: Some("< 8 GB VRAM or CPU-only fallback — very slow locally".into()),
        detail_tooltip: reason,
    }
}

// ---------------------------------------------------------------------------
// 2. Generation Parameters & Dynamic Render Time Estimator
// ---------------------------------------------------------------------------

/// Video generation mode: Text-to-Video or Image-to-Video.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoGenMode {
    #[default]
    TextToVideo,
    ImageToVideo,
}

impl VideoGenMode {
    pub fn as_id(self) -> &'static str {
        match self {
            Self::TextToVideo => "t2v",
            Self::ImageToVideo => "i2v",
        }
    }

    pub fn from_str_param(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace(['-', '_', ' '], "").as_str() {
            "t2v" | "texttovideo" | "text" => Some(Self::TextToVideo),
            "i2v" | "imagetovideo" | "image" => Some(Self::ImageToVideo),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::TextToVideo => "Text-to-Video",
            Self::ImageToVideo => "Image-to-Video",
        }
    }
}

/// Supported Wan 2.2 TI2V-5B output resolution presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoResolutionPreset {
    Sd720x480,
    #[default]
    Wide832x480,
    Vertical480x832,
    Hd1280x720,
}

impl VideoResolutionPreset {
    pub const ALL: [Self; 4] = [Self::Sd720x480, Self::Wide832x480, Self::Vertical480x832, Self::Hd1280x720];

    pub fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Sd720x480 => (720, 480),
            Self::Wide832x480 => (832, 480),
            Self::Vertical480x832 => (480, 832),
            Self::Hd1280x720 => (1280, 720),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Sd720x480 => "720×480",
            Self::Wide832x480 => "832×480",
            Self::Vertical480x832 => "480×832",
            Self::Hd1280x720 => "1280×720",
        }
    }

    pub fn as_id(self) -> &'static str {
        match self {
            Self::Sd720x480 => "720x480",
            Self::Wide832x480 => "832x480",
            Self::Vertical480x832 => "480x832",
            Self::Hd1280x720 => "1280x720",
        }
    }

    pub fn from_str_param(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace(['×', ' '], "x").as_str() {
            "720x480" => Some(Self::Sd720x480),
            "832x480" => Some(Self::Wide832x480),
            "480x832" | "480x832(9:16)" | "vertical" | "9:16" => Some(Self::Vertical480x832),
            "1280x720" | "720p" | "hd" => Some(Self::Hd1280x720),
            _ => None,
        }
    }
}

/// Supported clip duration presets (Wan 2.2 uses 16 fps with `4k + 1` frame counts: 49f = 3s, 81f = 5s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoDurationPreset {
    Sec3,
    #[default]
    Sec5,
}

impl VideoDurationPreset {
    pub fn seconds(self) -> u32 {
        match self {
            Self::Sec3 => 3,
            Self::Sec5 => 5,
        }
    }

    pub fn frames(self) -> u32 {
        match self {
            Self::Sec3 => 49,
            Self::Sec5 => 81,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Sec3 => "3s (49f)",
            Self::Sec5 => "5s (81f)",
        }
    }

    pub fn from_seconds(sec: u32) -> Self {
        if sec <= 3 { Self::Sec3 } else { Self::Sec5 }
    }
}

/// Style presets for the Smart Prompt Enhancer and 6-card visual Style & Effects grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoStylePreset {
    #[default]
    CinematicMoody,
    DocumentaryDramatic,
    CyberNeon,
    EerieMist,
    ActionDynamic,
    SubtleMotionI2v,
}

impl VideoStylePreset {
    pub const ALL: [Self; 6] = [
        Self::CinematicMoody,
        Self::DocumentaryDramatic,
        Self::CyberNeon,
        Self::EerieMist,
        Self::ActionDynamic,
        Self::SubtleMotionI2v,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CinematicMoody => "Cinematic",
            Self::DocumentaryDramatic => "Dark Doc",
            Self::CyberNeon => "Cyber Neon",
            Self::EerieMist => "Eerie Mist",
            Self::ActionDynamic => "High Action",
            Self::SubtleMotionI2v => "Subtle Motion",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Self::CinematicMoody => "Film light & depth",
            Self::DocumentaryDramatic => "Dramatic contrast",
            Self::CyberNeon => "Neon night glow",
            Self::EerieMist => "Foggy suspense",
            Self::ActionDynamic => "Dynamic energy",
            Self::SubtleMotionI2v => "Gentle motion",
        }
    }

    pub fn as_id(self) -> &'static str {
        match self {
            Self::CinematicMoody => "cinematicMoody",
            Self::DocumentaryDramatic => "documentaryDramatic",
            Self::CyberNeon => "cyberNeon",
            Self::EerieMist => "eerieMist",
            Self::ActionDynamic => "actionDynamic",
            Self::SubtleMotionI2v => "subtleMotionI2v",
        }
    }

    pub fn from_str_param(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace(['-', '_', ' ', '/', '(', ')'], "").as_str() {
            "cinematic" | "cinematicmoody" | "moody" => Some(Self::CinematicMoody),
            "documentary" | "documentarydramatic" | "dramatic" | "darkdoc" => Some(Self::DocumentaryDramatic),
            "cyber" | "cyberneon" | "neon" | "cyberpunk" => Some(Self::CyberNeon),
            "eerie" | "eeriemist" | "mist" | "foggy" => Some(Self::EerieMist),
            "action" | "actiondynamic" | "highaction" | "dynamic" => Some(Self::ActionDynamic),
            "subtle" | "subtlemotion" | "subtlemotioni2v" | "i2v" => Some(Self::SubtleMotionI2v),
            _ => None,
        }
    }
}

/// Camera motion presets wired into prompt refinement and the `camera_motion.safetensors` LoRA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoCameraPreset {
    #[default]
    Auto,
    SlowPushIn,
    DroneOrbit,
    FpvFlyThrough,
    CrashZoom,
    Handheld,
    StaticTripod,
}

impl VideoCameraPreset {
    pub const ALL: [Self; 7] = [
        Self::Auto,
        Self::SlowPushIn,
        Self::DroneOrbit,
        Self::FpvFlyThrough,
        Self::CrashZoom,
        Self::Handheld,
        Self::StaticTripod,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::SlowPushIn => "Slow Push-In",
            Self::DroneOrbit => "Drone Orbit",
            Self::FpvFlyThrough => "FPV Fly-Through",
            Self::CrashZoom => "Crash Zoom",
            Self::Handheld => "Handheld",
            Self::StaticTripod => "Static Tripod",
        }
    }

    pub fn as_id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::SlowPushIn => "slow_push_in",
            Self::DroneOrbit => "drone_orbit",
            Self::FpvFlyThrough => "fpv_fly_through",
            Self::CrashZoom => "crash_zoom",
            Self::Handheld => "handheld",
            Self::StaticTripod => "static_tripod",
        }
    }

    pub fn from_str_param(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace(['-', '_', ' '], "").as_str() {
            "auto" => Some(Self::Auto),
            "slowpushin" | "pushin" => Some(Self::SlowPushIn),
            "droneorbit" | "orbit" => Some(Self::DroneOrbit),
            "fpvflythrough" | "fpv" => Some(Self::FpvFlyThrough),
            "crashzoom" | "zoom" => Some(Self::CrashZoom),
            "handheld" => Some(Self::Handheld),
            "statictripod" | "static" | "tripod" => Some(Self::StaticTripod),
            _ => None,
        }
    }

    pub fn prompt_phrase(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::SlowPushIn => Some("smooth slow camera push-in"),
            Self::DroneOrbit => Some("sweeping aerial drone orbit camera"),
            Self::FpvFlyThrough => Some("fluid FPV drone fly-through camera"),
            Self::CrashZoom => Some("dramatic rapid crash zoom camera"),
            Self::Handheld => Some("natural organic handheld camera movement"),
            Self::StaticTripod => Some("locked-off static tripod camera"),
        }
    }
}

/// Full generation request parameters passed to [`estimate_render_time`] and sidecar workers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoGenParams {
    pub mode: VideoGenMode,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub steps: u32,
    pub seed: u64,
    pub reference_image: Option<String>,
    pub style_preset: VideoStylePreset,
    #[serde(default)]
    pub camera: VideoCameraPreset,
}

impl Default for VideoGenParams {
    fn default() -> Self {
        let (width, height) = VideoResolutionPreset::Wide832x480.dimensions();
        Self {
            mode: VideoGenMode::TextToVideo,
            prompt: String::new(),
            negative_prompt: DEFAULT_NEGATIVE_PROMPT.to_string(),
            width,
            height,
            frames: VideoDurationPreset::Sec5.frames(),
            steps: DEFAULT_STEPS,
            seed: 42,
            reference_image: None,
            style_preset: VideoStylePreset::CinematicMoody,
            camera: VideoCameraPreset::Auto,
        }
    }
}

/// Hardware baseline seconds-per-step at 832×480, 81 frames (5s).
pub fn baseline_seconds_per_step(hardware: &GpuProfile) -> f64 {
    if hardware.is_discrete && hardware.vendor == GpuVendor::Nvidia {
        if hardware.vram_mb >= VRAM_16GB_MB {
            return 2.5;
        }
        if hardware.vram_mb >= VRAM_8GB_MB {
            return 6.0;
        }
    }
    if hardware.is_discrete && hardware.vendor == GpuVendor::Amd {
        if hardware.vram_mb >= VRAM_16GB_MB {
            return 18.0;
        }
        if hardware.vram_mb >= VRAM_12GB_MB && hardware.system_ram_mb >= RAM_24GB_MB {
            return 36.0;
        }
        if hardware.vram_mb >= VRAM_8GB_MB {
            return 65.0;
        }
    }
    if hardware.is_discrete && hardware.vram_mb >= VRAM_8GB_MB {
        return 65.0;
    }
    240.0
}

/// Dynamically estimate total Wan 2.2 TI2V-5B render wall-clock time from host GPU specs and parameters.
///
/// Formula:
/// 1. Hardware baseline seconds per step at `832×480`, `81` frames (5s).
/// 2. Resolution multiplier: `(width * height) / (832.0 * 480.0)`.
/// 3. Duration/frame multiplier: `frames / 81.0`.
/// 4. Linear step count multiplier: `steps`.
/// 5. Mode overhead: `+12s` fixed VAE encoding for Image-to-Video, or `+10%` latent diffusion overhead
///    for Text-to-Video.
pub fn estimate_render_time(hardware: &GpuProfile, params: &VideoGenParams) -> Duration {
    let sec_per_step = baseline_seconds_per_step(hardware);
    let width = f64::from(params.width.clamp(64, 4096));
    let height = f64::from(params.height.clamp(64, 4096));
    let frames = f64::from(params.frames.clamp(1, 481));
    let steps = f64::from(params.steps.clamp(1, 200));

    let res_mult = (width * height) / BASELINE_PIXELS;
    let frame_mult = frames / BASELINE_FRAMES;
    let diffusion_secs = sec_per_step * res_mult * frame_mult * steps;

    let total_secs = match params.mode {
        VideoGenMode::ImageToVideo => diffusion_secs + 12.0,
        VideoGenMode::TextToVideo => diffusion_secs * 1.10,
    };

    let clamped = if total_secs.is_finite() { total_secs.round().clamp(1.0, 86_400.0) as u64 } else { 60 };
    Duration::from_secs(clamped)
}

/// Format an estimated render [`Duration`] as `~XX min YY sec` (or `~YY sec` when under 1 minute).
pub fn format_render_time(d: Duration) -> String {
    let total = d.as_secs();
    let mins = total / 60;
    let secs = total % 60;
    if mins == 0 {
        format!("~{secs} sec")
    } else {
        format!("~{mins} min {secs:02} sec")
    }
}

/// Format remaining minutes/seconds compactly for the live progress bar.
pub fn format_remaining_eta(d: Duration) -> String {
    let total = d.as_secs();
    let mins = total / 60;
    let secs = total % 60;
    if mins == 0 {
        format!("~{secs}s remaining")
    } else if secs == 0 {
        format!("~{mins} min remaining")
    } else {
        format!("~{mins}m {secs:02}s remaining")
    }
}

// ---------------------------------------------------------------------------
// 3. Smart Prompt Enhancer & Optional Clarifying Questions
// ---------------------------------------------------------------------------

/// Prompt dimension that can be refined via optional 1-click clarifying chips.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ClarifyingDimension {
    CameraMotion,
    Lighting,
    Pacing,
}

/// A 1-click chip option inside an optional clarifying question.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClarifyingChip {
    pub label: String,
    pub phrase: String,
}

/// An optional refinement question with 1-click chips shown under the prompt input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClarifyingQuestion {
    pub dimension: ClarifyingDimension,
    pub question: String,
    pub chips: Vec<ClarifyingChip>,
}

/// Output from [`enhance_video_prompt`] or [`enhance_video_prompt_with_llm`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptEnhancement {
    pub enhanced_prompt: String,
    pub negative_prompt: String,
    pub clarifying_questions: Vec<ClarifyingQuestion>,
    pub used_llm: bool,
}

fn contains_any(haystack_lower: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack_lower.contains(n))
}

/// Detect missing dimensions in the user's prompt (camera movement, lighting/time-of-day, action pacing)
/// and return up to 3 brief optional clarifying questions with 1-click answer chips.
pub fn detect_missing_dimensions(prompt: &str, mode: VideoGenMode) -> Vec<ClarifyingQuestion> {
    let lower = prompt.to_ascii_lowercase();
    let mut questions = Vec::new();

    let has_camera = contains_any(
        &lower,
        &[
            "zoom", "pan", "tilt", "track", "dolly", "orbit", "static", "locked", "handheld", "push-in", "push in", "pull-back", "pull back", "crane",
            "aerial", "drone", "steadicam", "camera", "камера", "приближаване",
        ],
    );
    if !has_camera {
        questions.push(ClarifyingQuestion {
            dimension: ClarifyingDimension::CameraMotion,
            question: "Camera motion?".into(),
            chips: vec![
                ClarifyingChip { label: "Slow Zoom-In".into(), phrase: "smooth slow camera zoom-in".into() },
                ClarifyingChip { label: "Tracking Shot".into(), phrase: "steady cinematic tracking shot".into() },
                ClarifyingChip { label: "Static".into(), phrase: "locked-off static tripod camera".into() },
            ],
        });
    }

    let has_lighting = contains_any(
        &lower,
        &[
            "night", "neon", "fog", "mist", "golden hour", "sunset", "sunrise", "sunlight", "daylight", "moody", "noir", "volumetric", "backlit",
            "rim light", "overcast", "shadow", "studio light", "candle", "dramatic light", "soft light", "нощ", "мъгла", "светлина",
        ],
    );
    if !has_lighting {
        let lighting_chips = match mode {
            VideoGenMode::TextToVideo => vec![
                ClarifyingChip { label: "Dark Night / Neon".into(), phrase: "dark night atmosphere with subtle neon reflections".into() },
                ClarifyingChip { label: "Foggy / Moody".into(), phrase: "moody diffused fog and soft volumetric rim lighting".into() },
                ClarifyingChip { label: "Golden Hour".into(), phrase: "warm golden hour sunlight with long soft shadows".into() },
            ],
            VideoGenMode::ImageToVideo => vec![
                ClarifyingChip { label: "Dark Night / Neon".into(), phrase: "subtle flickering night neon reflections".into() },
                ClarifyingChip { label: "Foggy / Moody".into(), phrase: "gently drifting mist with moody lighting".into() },
                ClarifyingChip { label: "Golden Hour".into(), phrase: "warm shifting golden hour sunlight".into() },
            ],
        };
        questions.push(ClarifyingQuestion {
            dimension: ClarifyingDimension::Lighting,
            question: "Lighting?".into(),
            chips: lighting_chips,
        });
    }

    let has_pacing = contains_any(
        &lower,
        &[
            "slow", "gentle", "subtle", "smooth", "dynamic", "fast", "rapid", "intense", "energetic", "steady", "calm", "time-lapse", "timelapse",
            "slow motion", "бавно", "динамично",
        ],
    );
    if !has_pacing {
        questions.push(ClarifyingQuestion {
            dimension: ClarifyingDimension::Pacing,
            question: "Speed?".into(),
            chips: vec![
                ClarifyingChip { label: "Slow & Smooth".into(), phrase: "slow and smooth deliberate pacing".into() },
                ClarifyingChip { label: "Steady Natural".into(), phrase: "steady natural real-time motion".into() },
                ClarifyingChip { label: "Dynamic".into(), phrase: "crisp dynamic energetic motion".into() },
            ],
        });
    }

    questions.truncate(3);
    questions
}

/// Cleanly merge a selected clarifying chip phrase into `prompt` without duplicating it.
pub fn apply_clarifying_chip(prompt: &str, phrase: &str) -> String {
    let trimmed = prompt.trim().trim_end_matches([',', '.', ';']).trim();
    let add = phrase.trim();
    if add.is_empty() {
        return prompt.to_string();
    }
    if trimmed.is_empty() {
        return add.to_string();
    }
    if trimmed.to_ascii_lowercase().contains(&add.to_ascii_lowercase()) {
        return trimmed.to_string();
    }
    format!("{trimmed}, {add}")
}

/// Remove prompt terms known to degrade Wan 2.2 480p output (heavy grain, unreadable text overlays).
fn sanitize_480p_hazards(raw: &str) -> String {
    let mut out = raw.trim().to_string();
    for hazard in ["heavy film grain", "35mm grain", "film grain", "text overlay", "subtitles", "watermark"] {
        let lower = out.to_ascii_lowercase();
        if let Some(idx) = lower.find(hazard)
            && out.is_char_boundary(idx)
            && out.is_char_boundary(idx + hazard.len())
        {
            out.replace_range(idx..idx + hazard.len(), "");
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Deterministic offline Rust prompt enhancer for Wan 2.2 TI2V-5B.
pub fn enhance_video_prompt(raw_prompt: &str, style: VideoStylePreset, mode: VideoGenMode) -> PromptEnhancement {
    enhance_video_prompt_with_camera(raw_prompt, style, mode, VideoCameraPreset::Auto)
}

/// Deterministic offline Rust prompt enhancer for Wan 2.2 TI2V-5B with an optional explicit [`VideoCameraPreset`].
pub fn enhance_video_prompt_with_camera(
    raw_prompt: &str,
    style: VideoStylePreset,
    mode: VideoGenMode,
    camera: VideoCameraPreset,
) -> PromptEnhancement {
    let clarifying_questions = detect_missing_dimensions(raw_prompt, mode);
    let cleaned = sanitize_480p_hazards(raw_prompt);
    let lower = cleaned.to_ascii_lowercase();

    let (style_camera_clause, lighting_clause, coherence_clause) = match style {
        VideoStylePreset::CinematicMoody => (
            "slow controlled dolly-in camera movement",
            "warm golden film lighting with rich depth and soft shadows",
            "clean cinematic composition, natural temporal coherence, crisp detail without film grain",
        ),
        VideoStylePreset::DocumentaryDramatic => (
            "steady grounded documentary camera framing with gentle micro-movement",
            "dramatic high-contrast directional shadows and moody practical light",
            "authentic lifelike motion, sharp subject focus, clean visual clarity",
        ),
        VideoStylePreset::CyberNeon => (
            "smooth gliding neon street tracking camera",
            "vibrant electric violet and cyan neon glow reflecting on wet surfaces at night",
            "vivid nocturnal atmosphere, crisp reflections, clean coherent frames",
        ),
        VideoStylePreset::EerieMist => (
            "slow suspenseful creeping push-in camera",
            "dense atmospheric mist with cool emerald-teal diffused rim lighting",
            "haunting calm pacing, drifting fog layers, smooth temporal stability",
        ),
        VideoStylePreset::ActionDynamic => (
            "smooth dynamic tracking camera following one clear main action",
            "high-energy sunlit contrast with crisp silhouettes and rim glow",
            "fluid coherent motion, stable anatomy, zero erratic jitter",
        ),
        VideoStylePreset::SubtleMotionI2v => (
            "minimal gentle camera drift keeping composition stable",
            "consistent ambient lighting matching the source frame",
            "gentle lifelike micro-motion, smooth temporal stability, preserving original subject details",
        ),
    };
    let camera_clause = camera.prompt_phrase().unwrap_or(style_camera_clause);

    let use_i2v_phrasing = mode == VideoGenMode::ImageToVideo || style == VideoStylePreset::SubtleMotionI2v;
    let enhanced_prompt = if use_i2v_phrasing {
        let motion_core = if cleaned.is_empty() {
            "gentle breathing motion, subtle hair and fabric sway, and soft ambient background movement".to_string()
        } else {
            cleaned.trim_end_matches('.').to_string()
        };
        let mut parts = vec![format!("Animate the reference frame with {motion_core}")];
        if !contains_any(&lower, &["camera", "zoom", "pan", "tilt", "static", "dolly", "track"]) {
            parts.push(camera_clause.to_string());
        }
        parts.push(coherence_clause.to_string());
        parts.join(", ")
    } else {
        let subject_core = if cleaned.is_empty() {
            "a cinematic wide shot of a lone figure standing in an atmospheric landscape".to_string()
        } else {
            cleaned.trim_end_matches('.').to_string()
        };
        let mut parts = vec![subject_core];
        if !contains_any(&lower, &["camera", "zoom", "pan", "tilt", "static", "dolly", "track", "orbit", "aerial"]) {
            parts.push(camera_clause.to_string());
        }
        if !contains_any(
            &lower,
            &["lighting", "sunlight", "daylight", "moonlight", "backlit", "rim light", "night", "neon", "fog", "mist", "sunset", "golden hour", "moody", "shadow"],
        ) {
            parts.push(lighting_clause.to_string());
        }
        parts.push(coherence_clause.to_string());
        parts.join(", ")
    };

    PromptEnhancement {
        enhanced_prompt,
        negative_prompt: DEFAULT_NEGATIVE_PROMPT.to_string(),
        clarifying_questions,
        used_llm: false,
    }
}

/// Enhance a video prompt using a configured local LLM endpoint (e.g. Ollama) when reachable,
/// seamlessly falling back to deterministic [`enhance_video_prompt`] when offline or unconfigured.
pub fn enhance_video_prompt_with_llm(
    raw_prompt: &str,
    style: VideoStylePreset,
    mode: VideoGenMode,
    llm_endpoint: Option<&str>,
) -> PromptEnhancement {
    enhance_video_prompt_with_llm_and_camera(raw_prompt, style, mode, VideoCameraPreset::Auto, llm_endpoint)
}

/// Like [`enhance_video_prompt_with_llm`], also incorporating an explicit [`VideoCameraPreset`].
pub fn enhance_video_prompt_with_llm_and_camera(
    raw_prompt: &str,
    style: VideoStylePreset,
    mode: VideoGenMode,
    camera: VideoCameraPreset,
    llm_endpoint: Option<&str>,
) -> PromptEnhancement {
    let fallback = enhance_video_prompt_with_camera(raw_prompt, style, mode, camera);
    let Some(endpoint) = llm_endpoint.map(str::trim).filter(|s| !s.is_empty()) else {
        return fallback;
    };
    if raw_prompt.trim().is_empty() {
        return fallback;
    }

    #[cfg(any(target_arch = "wasm32", test))]
    {
        let _ = endpoint;
        fallback
    }

    #[cfg(all(not(target_arch = "wasm32"), not(test)))]
    {
        let mut out = fallback;
        if let Some(rewritten) = try_rewrite_prompt_ollama(endpoint, raw_prompt, style, mode) {
            out.enhanced_prompt = sanitize_480p_hazards(&rewritten);
            out.used_llm = true;
        }
        out
    }
}

#[cfg(all(not(target_arch = "wasm32"), not(test)))]
fn try_rewrite_prompt_ollama(endpoint: &str, raw_prompt: &str, style: VideoStylePreset, mode: VideoGenMode) -> Option<String> {
    use std::io::Read as _;

    let url = format!("{}/api/generate", endpoint.trim_end_matches('/'));
    let mode_instr = match mode {
        VideoGenMode::ImageToVideo => {
            "Mode is Image-to-Video: describe ONLY smooth, natural motion and subtle camera movement starting from the reference frame. Do not re-invent static subject appearance."
        }
        VideoGenMode::TextToVideo => {
            "Mode is Text-to-Video: specify subject, one clear action, camera movement, and atmospheric lighting."
        }
    };
    let sys = format!(
        "You are a prompt engineer for Wan 2.2 TI2V-5B video generation. Translate non-English input into natural English. {mode_instr} Style preset: {}. Avoid heavy film grain, text overlays, or unreadable text that degrade at 480p. Return ONLY the final single-paragraph English prompt with no quotes or preamble.",
        style.label()
    );
    let body = json!({
        "model": "llama3.2",
        "prompt": format!("{sys}\nInput: {raw_prompt}"),
        "stream": false,
    });
    let agent = ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .timeout_connect(Some(Duration::from_millis(250)))
            .timeout_global(Some(Duration::from_secs(5)))
            .build(),
    );
    let resp = agent.post(&url).header("Content-Type", "application/json").send(body.to_string().as_bytes()).ok()?;
    let mut text = String::new();
    resp.into_body().into_reader().take(32 * 1024).read_to_string(&mut text).ok()?;
    let outer: Value = serde_json::from_str(&text).ok()?;
    let out = outer.get("response").and_then(Value::as_str)?.trim().trim_matches('"').trim();
    if out.len() >= 10 { Some(out.to_string()) } else { None }
}

// ---------------------------------------------------------------------------
// 4. Lifecycle Status, Sidecar Directory & Provisioning Pipeline
// ---------------------------------------------------------------------------

/// Lifecycle state of the managed AI Video Gen runtime & active generation jobs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum VideoGenStatus {
    #[default]
    NotInstalled,
    Downloading {
        downloaded_bytes: u64,
        total_bytes: u64,
        stage: String,
    },
    Ready,
    Generating {
        current_step: u32,
        total_steps: u32,
        #[serde(with = "duration_secs")]
        elapsed: Duration,
    },
    Error(String),
}

mod duration_secs {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_u64(d.as_secs())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Duration, D::Error> {
        u64::deserialize(d).map(Duration::from_secs)
    }
}

/// Persisted sidecar configuration written to `<data_dir>/ai-video/config.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SidecarConfig {
    pub installed: bool,
    pub model_id: String,
    pub backend: ComputeBackend,
    pub memory_offload: bool,
    pub vram_mb: u64,
    pub python_exe: Option<String>,
    pub weights_path: Option<String>,
}

/// Shared runtime state held on [`Session`] so both UI and commands can inspect live progress.
#[derive(Clone, Debug, Default)]
pub struct VideoGenRuntimeState {
    pub status: VideoGenStatus,
    pub last_output_path: Option<String>,
    pub last_error: Option<String>,
    pub active_job_id: Option<u64>,
}

/// Pending background AI Video Gen job (download or video render) polled from `Session::poll_persistence`.
pub struct PendingVideoGenJob {
    pub job: u64,
    pub is_download: bool,
    pub result_path: Arc<Mutex<Option<String>>>,
}

/// Resolve the managed AI Video Gen directory:
/// - `ORPHEUS_DATA_DIR` / `FILMCRAFT_DATA_DIR` override -> `<override>/ai-video`
/// - Windows -> `%LOCALAPPDATA%\Orpheus\ai-video` (falling back to `default_data_dir()/ai-video`)
/// - macOS / Linux -> `<default_data_dir>/ai-video`
pub fn ai_video_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = env("ORPHEUS_DATA_DIR").or_else(|| env("FILMCRAFT_DATA_DIR")) {
        return Some(d.join("ai-video"));
    }
    if cfg!(windows)
        && let Some(local) = env("LOCALAPPDATA")
    {
        return Some(local.join("Orpheus").join("ai-video"));
    }
    crate::autosave::default_data_dir().map(|d| d.join("ai-video"))
}

pub fn config_path_in(root: &Path) -> PathBuf {
    root.join("config.json")
}

pub fn runner_script_path_in(root: &Path) -> PathBuf {
    root.join("runner.py")
}

pub fn weights_dir_in(root: &Path) -> PathBuf {
    root.join("models").join("wan2.2-ti2v-5b")
}

pub fn loras_dir_in(root: &Path) -> PathBuf {
    root.join("loras")
}

pub fn outputs_dir_in(root: &Path) -> PathBuf {
    root.join("outputs")
}

/// Inspect `<ai_video_dir>` on disk to determine whether the managed Wan 2.2 runtime is ready.
pub fn is_runtime_installed_in(root: &Path) -> bool {
    let cfg_path = config_path_in(root);
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(cfg) = serde_json::from_str::<SidecarConfig>(&raw) else {
        return false;
    };
    if !cfg.installed || !runner_script_path_in(root).is_file() {
        return false;
    }
    cfg.weights_path.as_deref().is_some_and(|w| Path::new(w).is_file())
}

/// Returns `true` only when `ORPHEUS_AI_VIDEO_DRY_RUN=1` is explicitly set in the process environment.
pub fn is_dry_run_env() -> bool {
    std::env::var_os("ORPHEUS_AI_VIDEO_DRY_RUN").is_some_and(|v| v == "1")
}

pub fn is_runtime_installed() -> bool {
    is_dry_run_env() || ai_video_dir().is_some_and(|d| is_runtime_installed_in(&d))
}

/// Read the current [`VideoGenStatus`] combining live session state with on-disk installation status.
pub fn current_status(s: &Session) -> VideoGenStatus {
    let st = lock(&s.ai_video_gen_state).status.clone();
    match st {
        VideoGenStatus::Downloading { .. } | VideoGenStatus::Generating { .. } | VideoGenStatus::Error(_) => st,
        VideoGenStatus::Ready => VideoGenStatus::Ready,
        VideoGenStatus::NotInstalled => {
            if is_runtime_installed() {
                VideoGenStatus::Ready
            } else {
                VideoGenStatus::NotInstalled
            }
        }
    }
}

/// Quantized Wan 2.2 TI2V-5B artifacts fetched during one-click provisioning (~11.5 GB total).
#[cfg(not(target_arch = "wasm32"))]
struct ProvisionArtifact {
    stage: &'static str,
    rel_path: &'static str,
    approx_bytes: u64,
    mirrors: &'static [&'static str],
}

#[cfg(not(target_arch = "wasm32"))]
const WAN22_ARTIFACTS: &[ProvisionArtifact] = &[
    ProvisionArtifact {
        stage: "Downloading Wan 2.2 TI2V-5B diffusion weights (FP16)",
        rel_path: "models/wan2.2-ti2v-5b/wan2.2_ti2v_5B_fp16.safetensors",
        approx_bytes: 5_850_000_000,
        mirrors: &[
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        ],
    },
    ProvisionArtifact {
        stage: "Downloading UMT5-XXL text encoder (FP8)",
        rel_path: "models/wan2.2-ti2v-5b/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        approx_bytes: 5_100_000_000,
        mirrors: &[
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        ],
    },
    ProvisionArtifact {
        stage: "Downloading Wan 2.2 3D VAE",
        rel_path: "models/wan2.2-ti2v-5b/wan2.2_vae.safetensors",
        approx_bytes: 1_398_030_976,
        mirrors: &[
            "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors",
        ],
    },
    ProvisionArtifact {
        stage: "Downloading Fast Turbo distillation LoRA skill",
        rel_path: "loras/turbo_fast.safetensors",
        approx_bytes: 320_000_000,
        mirrors: &[
            "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
            "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors",
        ],
    },
    ProvisionArtifact {
        stage: "Downloading Camera Motion LoRA skill",
        rel_path: "loras/camera_motion.safetensors",
        approx_bytes: 320_000_000,
        mirrors: &[
            "https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera/resolve/main/diffusion_pytorch_model.safetensors",
        ],
    },
    ProvisionArtifact {
        stage: "Downloading Cinematic Detail LoRA skill",
        rel_path: "loras/cinematic_detail.safetensors",
        approx_bytes: 326_000_000,
        mirrors: &[
            "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_UnifiedReward/Wan22_T2V_UnifiedReward-Flex_LoRA_HIGH_rank64_bf16.safetensors",
            "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_relight/WanAnimate_relight_lora_fp16_resized_from_128_to_dynamic_22.safetensors",
        ],
    },
];

/// Portable Python / Wan2GP-compatible sidecar runner script written to `<data_dir>/ai-video/runner.py`.
/// Emits structured JSON progress lines (`{"step": i, "total": N, "stage": "..."}`) on stdout.
const SIDECAR_RUNNER_PY: &str = r#"#!/usr/bin/env python3
"""Orpheus Managed Wan 2.2 TI2V-5B Sidecar Runner (CUDA / DirectML / Offload)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time


def emit(step: int, total: int, stage: str) -> None:
    print(json.dumps({"step": step, "total": total, "stage": stage}), flush=True)


def select_device(backend: str):
    import torch
    if backend == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if backend == "directml":
        try:
            import torch_directml
            return torch_directml.device()
        except Exception:
            pass
    if backend == "rocm" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_dry_run(args) -> int:
    # Verify runner.py syntax compiles cleanly on the host Python interpreter
    with open(__file__, "r", encoding="utf-8") as fh:
        compile(fh.read(), __file__, "exec")

    emit(0, args.steps, f"Dry-run: initializing Wan 2.2 TI2V-5B ({args.backend}, camera={args.camera}, style={args.style})")
    for i in range(1, args.steps + 1):
        emit(i, args.steps, f"Step {i}/{args.steps}")
        time.sleep(0.01)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("ERROR: ffmpeg not found on PATH for --dry-run test clip generation.", file=sys.stderr, flush=True)
        return 3

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    duration_sec = max(1.0, round(args.frames / 16.0, 2))
    cmd = [
        ffmpeg,
        "-y",
        "-f", "lavfi",
        "-i", f"testsrc2=size={args.width}x{args.height}:rate=16:duration={duration_sec}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        args.output,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(f"ERROR: ffmpeg dry-run encode failed: {proc.stderr}", file=sys.stderr, flush=True)
        return proc.returncode

    emit(args.steps, args.steps, "Exported MP4 (dry-run)")
    return 0


def load_optional_lora(pipe, path: str, adapter_name: str, weight: float, active_names: list, active_weights: list) -> None:
    if not os.path.isfile(path):
        print(f"WARN: Optional LoRA skill not found ({path}); continuing without {adapter_name}.", file=sys.stderr, flush=True)
        return
    try:
        pipe.load_lora_weights(path, adapter_name=adapter_name)
        active_names.append(adapter_name)
        active_weights.append(weight)
    except Exception as exc:
        print(f"WARN: Failed to load LoRA skill {adapter_name} ({exc}); continuing with base model.", file=sys.stderr, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Orpheus Wan 2.2 TI2V-5B Runner")
    parser.add_argument("--mode", choices=["t2v", "i2v"], default="t2v")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["cuda", "directml", "rocm", "cpu"], default="cpu")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--lora-dir", default="")
    parser.add_argument("--camera", default="auto")
    parser.add_argument("--style", default="cinematicMoody")
    parser.add_argument("--image", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run or os.environ.get("ORPHEUS_AI_VIDEO_DRY_RUN") == "1":
        return run_dry_run(args)

    emit(0, args.steps, f"Loading Wan 2.2 TI2V-5B ({args.backend}, offload={args.offload})")
    try:
        import torch
        from diffusers import WanImageToVideoPipeline, WanPipeline
        from diffusers.utils import export_to_video, load_image
    except Exception as exc:
        print(f"ERROR: Missing Python runtime dependencies ({exc}). Run setup or connect a Custom Local Endpoint.", file=sys.stderr, flush=True)
        return 2

    device = select_device(args.backend)
    # DirectML (privateuseone) requires float16; bfloat16 is unsupported on DirectML.
    dtype = torch.float16 if (args.backend == "directml" or device.type != "cpu") else torch.float32
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    pipe_cls = WanImageToVideoPipeline if (args.mode == "i2v" and args.image) else WanPipeline
    index_json = os.path.join(args.model_dir, "model_index.json")
    if os.path.isfile(index_json):
        pipe = pipe_cls.from_pretrained(args.model_dir, torch_dtype=dtype, local_files_only=True)
    else:
        from diffusers import AutoencoderKLWan, WanTransformer3DModel
        transformer_path = os.path.join(args.model_dir, "wan2.2_ti2v_5B_fp16.safetensors")
        vae_path = os.path.join(args.model_dir, "wan2.2_vae.safetensors")
        transformer = WanTransformer3DModel.from_single_file(transformer_path, torch_dtype=dtype, local_files_only=True)
        vae = AutoencoderKLWan.from_single_file(vae_path, torch_dtype=dtype, local_files_only=True)
        pipe = pipe_cls.from_pretrained(
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            transformer=transformer,
            vae=vae,
            torch_dtype=dtype,
            local_files_only=True,
        )

    # Activate built-in Wan 2.2 LoRA skills with graceful fallback if any adapter is missing/incompatible.
    lora_dir = args.lora_dir or os.path.join(os.path.dirname(os.path.dirname(args.model_dir)), "loras")
    active_names = []
    active_weights = []
    if args.steps <= 8:
        load_optional_lora(pipe, os.path.join(lora_dir, "turbo_fast.safetensors"), "turbo_fast", 1.0, active_names, active_weights)
    if args.camera in ("slow_push_in", "drone_orbit", "fpv_fly_through", "crash_zoom", "handheld"):
        load_optional_lora(pipe, os.path.join(lora_dir, "camera_motion.safetensors"), "camera_motion", 0.8, active_names, active_weights)
    if args.style in ("cinematicMoody", "documentaryDramatic"):
        load_optional_lora(pipe, os.path.join(lora_dir, "cinematic_detail.safetensors"), "cinematic_detail", 0.6, active_names, active_weights)
    if active_names and hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(active_names, adapter_weights=active_weights)
        except Exception as exc:
            print(f"WARN: Failed to blend LoRA adapters ({exc}); continuing with base model.", file=sys.stderr, flush=True)

    if args.backend == "directml":
        if args.offload and hasattr(pipe, "enable_sequential_cpu_offload"):
            try:
                pipe.enable_sequential_cpu_offload(device=device)
            except Exception:
                pipe.to(device)
        else:
            pipe.to(device)
    elif args.offload and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    def on_step(_pipe, step_index, _timestep, callback_kwargs):
        emit(step_index + 1, args.steps, f"Denoising step {step_index + 1}/{args.steps}")
        return callback_kwargs

    kwargs = {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "height": args.height,
        "width": args.width,
        "num_frames": args.frames,
        "num_inference_steps": args.steps,
        "generator": generator,
        "callback_on_step_end": on_step,
    }
    if args.mode == "i2v" and args.image:
        emit(0, args.steps, "Encoding reference frame via VAE")
        kwargs["image"] = load_image(args.image)

    result = pipe(**kwargs)
    frames = result.frames[0]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    export_to_video(frames, args.output, fps=16)
    emit(args.steps, args.steps, "Exported MP4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"#;

#[cfg(not(target_arch = "wasm32"))]
fn detect_python_executable(root: &Path) -> Option<String> {
    let embedded = if cfg!(windows) {
        [root.join("venv").join("Scripts").join("python.exe"), root.join("python").join("python.exe")]
    } else {
        [root.join("venv").join("bin").join("python3"), root.join("python").join("bin").join("python3")]
    };
    for cand in &embedded {
        if cand.is_file() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    for name in ["python3", "python", "py"] {
        if std::process::Command::new(name)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
        {
            return Some(name.to_string());
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn setup_python_venv_if_available(root: &Path, assessment: &HardwareAssessment, prog: &Progress) -> Option<String> {
    let venv_dir = root.join("venv");
    let venv_py = if cfg!(windows) { venv_dir.join("Scripts").join("python.exe") } else { venv_dir.join("bin").join("python3") };
    if venv_py.is_file() {
        return Some(venv_py.to_string_lossy().into_owned());
    }
    // `torch-directml` provides Windows wheels for Python 3.10/3.11; prefer `py -3.11` / `py -3.10` when available.
    let host_py = detect_python_executable(root)?;
    *lock(&prog.status) = "Creating isolated Python runtime environment…".into();
    let ok = std::process::Command::new(&host_py)
        .args(["-m", "venv"])
        .arg(&venv_dir)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !ok || !venv_py.is_file() {
        return Some(host_py);
    }

    let packages: &[&str] = match assessment.backend {
        ComputeBackend::DirectMl => &["torch==2.4.1", "torch-directml==0.2.5.dev240914", "diffusers>=0.33.0", "transformers>=4.49.0", "accelerate", "safetensors", "imageio[ffmpeg]"],
        ComputeBackend::Cuda | ComputeBackend::Rocm | ComputeBackend::Cpu => &["torch", "diffusers>=0.33.0", "transformers>=4.49.0", "accelerate", "safetensors", "imageio[ffmpeg]"],
    };
    *lock(&prog.status) = format!("Configuring {} runtime packages…", assessment.backend.label());
    let _ = std::process::Command::new(&venv_py)
        .args(["-m", "pip", "install", "--quiet", "--disable-pip-version-check"])
        .args(packages)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    Some(venv_py.to_string_lossy().into_owned())
}

#[cfg(not(target_arch = "wasm32"))]
fn provision_sidecar_blocking(root: &Path, assessment: &HardwareAssessment, state: &Arc<Mutex<VideoGenRuntimeState>>, prog: &Arc<Progress>) -> std::result::Result<(), String> {
    std::fs::create_dir_all(weights_dir_in(root)).map_err(|e| format!("create ai-video folder: {e}"))?;
    std::fs::create_dir_all(loras_dir_in(root)).map_err(|e| format!("create loras folder: {e}"))?;
    std::fs::create_dir_all(outputs_dir_in(root)).map_err(|e| format!("create outputs folder: {e}"))?;

    let runner_path = runner_script_path_in(root);
    std::fs::write(&runner_path, SIDECAR_RUNNER_PY).map_err(|e| format!("write sidecar runner: {e}"))?;

    lock(state).status = VideoGenStatus::Downloading {
        downloaded_bytes: 0,
        total_bytes: MODEL_APPROX_TOTAL_BYTES,
        stage: "Preparing isolated Python runtime".into(),
    };
    let python_exe = setup_python_venv_if_available(root, assessment, prog);

    let mut base_done = 0u64;
    let mut primary_weights: Option<String> = None;

    for artifact in WAN22_ARTIFACTS {
        if prog.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let dest = root.join(artifact.rel_path);
        if std::fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() > 1024 * 1024) {
            let sz = std::fs::metadata(&dest).map_or(artifact.approx_bytes, |m| m.len());
            base_done = base_done.saturating_add(sz);
            prog.done.store(base_done, Ordering::Relaxed);
            if primary_weights.is_none() {
                primary_weights = Some(dest.to_string_lossy().into_owned());
            }
            continue;
        }

        lock(state).status = VideoGenStatus::Downloading {
            downloaded_bytes: base_done,
            total_bytes: MODEL_APPROX_TOTAL_BYTES,
            stage: artifact.stage.into(),
        };
        *lock(&prog.status) = format!("{}…", artifact.stage);

        let mut last_err = String::from("no download mirror succeeded");
        let mut ok = false;
        for &url in artifact.mirrors {
            if prog.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            match crate::subtitles::download_url_to_path_with_offset(url, &dest, artifact.approx_bytes, prog, base_done, MODEL_APPROX_TOTAL_BYTES) {
                Ok(()) => {
                    let sz = std::fs::metadata(&dest).map_or(artifact.approx_bytes, |m| m.len());
                    base_done = base_done.saturating_add(sz);
                    lock(state).status = VideoGenStatus::Downloading {
                        downloaded_bytes: base_done,
                        total_bytes: MODEL_APPROX_TOTAL_BYTES,
                        stage: artifact.stage.into(),
                    };
                    if primary_weights.is_none() {
                        primary_weights = Some(dest.to_string_lossy().into_owned());
                    }
                    ok = true;
                    break;
                }
                Err(e) => {
                    if e == "Cancelled" {
                        return Err(e);
                    }
                    last_err = e;
                }
            }
        }
        if !ok {
            return Err(format!("{} failed: {last_err}", artifact.stage));
        }
    }

    let cfg = SidecarConfig {
        installed: true,
        model_id: "wan2.2-ti2v-5b".into(),
        backend: assessment.backend,
        memory_offload: assessment.offload_enabled,
        vram_mb: assessment.profile.vram_mb,
        python_exe,
        weights_path: primary_weights,
    };
    let json_text = serde_json::to_string_pretty(&cfg).map_err(|e| format!("serialize sidecar config: {e}"))?;
    std::fs::write(config_path_in(root), json_text).map_err(|e| format!("write sidecar config: {e}"))?;

    lock(state).status = VideoGenStatus::Ready;
    lock(state).last_error = None;
    Ok(())
}

// ---------------------------------------------------------------------------
// 5. Custom Local Endpoint (Wan2GP / ComfyUI) & Local Sidecar Execution
// ---------------------------------------------------------------------------

/// Probe an optional custom local Wan2GP / ComfyUI endpoint (`http://127.0.0.1:7860` etc.).
pub fn probe_custom_endpoint(url: &str) -> std::result::Result<String, String> {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("Endpoint URL is empty".into());
    }
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err("Endpoint URL must start with http:// or https://".into());
    }

    #[cfg(target_arch = "wasm32")]
    {
        Err("Custom local endpoint probing is unavailable on wasm32".into())
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let agent = ureq::Agent::new_with_config(ureq::config::Config::builder().timeout_global(Some(Duration::from_secs(4))).build());
        if agent.get(&format!("{trimmed}/config")).call().is_ok() {
            return Ok("Connected (Wan2GP / Gradio API)".into());
        }
        if agent.get(&format!("{trimmed}/system_stats")).call().is_ok() {
            return Ok("Connected (ComfyUI REST API)".into());
        }
        if agent.get(trimmed).call().is_ok() {
            return Ok("Connected (Local HTTP Server)".into());
        }
        Err(format!("Could not reach {trimmed}"))
    }
}

/// Parse a progress step line emitted by `runner.py` (either JSON `{"step": 3, "total": 25}` or `Step 3/25`).
pub fn parse_runner_step_line(line: &str) -> Option<(u32, u32, Option<String>)> {
    let trimmed = line.trim();
    if trimmed.starts_with('{')
        && let Ok(v) = serde_json::from_str::<Value>(trimmed)
        && let (Some(step), Some(total)) = (v.get("step").and_then(Value::as_u64), v.get("total").and_then(Value::as_u64))
    {
        let stage = v.get("stage").and_then(Value::as_str).map(str::to_string);
        return Some((step.min(u32::MAX as u64) as u32, total.clamp(1, u32::MAX as u64) as u32, stage));
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(pos) = lower.find("step ") {
        let rest = &trimmed[pos + 5..];
        let token = rest.split_whitespace().next()?;
        let (a, b) = token.split_once('/')?;
        let step = a.trim().parse::<u32>().ok()?;
        let total = b.trim().trim_end_matches([',', '.', ':']).parse::<u32>().ok()?.max(1);
        return Some((step, total, None));
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn update_generation_progress(
    state: &Arc<Mutex<VideoGenRuntimeState>>,
    prog: &Arc<Progress>,
    current_step: u32,
    total_steps: u32,
    started_at: web_time::Instant,
    est_total: Duration,
) {
    let total = total_steps.max(1);
    let step = current_step.min(total);
    let elapsed = started_at.elapsed();
    prog.done.store(u64::from(step), Ordering::Relaxed);
    prog.total.store(u64::from(total), Ordering::Relaxed);

    let remaining = if step > 0 {
        let per_step = elapsed.as_secs_f64() / f64::from(step);
        Duration::from_secs((per_step * f64::from(total.saturating_sub(step))).round().max(0.0) as u64)
    } else {
        est_total
    };
    *lock(&prog.status) = format!("Step {step}/{total} — {}", format_remaining_eta(remaining));
    lock(state).status = VideoGenStatus::Generating { current_step: step, total_steps: total, elapsed };
}

#[cfg(not(target_arch = "wasm32"))]
fn generate_via_custom_endpoint_blocking(
    endpoint: &str,
    params: &VideoGenParams,
    out_path: &Path,
    state: &Arc<Mutex<VideoGenRuntimeState>>,
    prog: &Arc<Progress>,
    est_total: Duration,
) -> std::result::Result<PathBuf, String> {
    use std::io::Read as _;

    let base = endpoint.trim().trim_end_matches('/');
    let started_at = web_time::Instant::now();
    update_generation_progress(state, prog, 0, params.steps, started_at, est_total);

    let agent = ureq::Agent::new_with_config(ureq::config::Config::builder().timeout_global(Some(Duration::from_secs(600))).build());
    let payload = json!({
        "data": [
            params.mode.as_id(),
            params.prompt,
            params.negative_prompt,
            params.width,
            params.height,
            params.frames,
            params.steps,
            params.seed,
            params.reference_image.clone().unwrap_or_default(),
        ]
    });

    // Try standard Wan2GP / Gradio `/api/predict` endpoint first.
    let predict_url = format!("{base}/api/predict");
    let resp = agent
        .post(&predict_url)
        .header("Content-Type", "application/json")
        .send(payload.to_string().as_bytes())
        .map_err(|e| format!("Custom endpoint request failed ({predict_url}): {e}"))?;

    if prog.cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }

    let mut body = String::new();
    resp.into_body().into_reader().take(1024 * 1024).read_to_string(&mut body).map_err(|e| format!("read endpoint response: {e}"))?;
    let parsed: Value = serde_json::from_str(&body).map_err(|e| format!("invalid JSON from endpoint: {e}"))?;

    let video_ref = parsed
        .pointer("/data/0/video/path")
        .or_else(|| parsed.pointer("/data/0/path"))
        .or_else(|| parsed.pointer("/data/0"))
        .and_then(Value::as_str)
        .ok_or_else(|| "Custom endpoint did not return a video file path or URL".to_string())?;

    if let Some(parent) = out_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    if video_ref.starts_with("http://") || video_ref.starts_with("https://") {
        crate::subtitles::download_url_to_path(video_ref, out_path, 4_000_000, prog)?;
    } else if Path::new(video_ref).is_file() {
        std::fs::copy(video_ref, out_path).map_err(|e| format!("copy generated video: {e}"))?;
    } else {
        let file_url = format!("{base}/file={video_ref}");
        crate::subtitles::download_url_to_path(&file_url, out_path, 4_000_000, prog)?;
    }

    update_generation_progress(state, prog, params.steps, params.steps, started_at, Duration::ZERO);
    Ok(out_path.to_path_buf())
}

#[cfg(not(target_arch = "wasm32"))]
struct SidecarRunOpts {
    est_total: Duration,
    dry_run: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn generate_via_local_sidecar_blocking(
    root: &Path,
    assessment: &HardwareAssessment,
    params: &VideoGenParams,
    out_path: &Path,
    state: &Arc<Mutex<VideoGenRuntimeState>>,
    prog: &Arc<Progress>,
    opts: SidecarRunOpts,
) -> std::result::Result<PathBuf, String> {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let (backend, memory_offload, python_exe) = if opts.dry_run {
        let py = detect_python_executable(root)
            .ok_or_else(|| "Python executable not found on PATH for dry-run.".to_string())?;
        (assessment.backend, assessment.offload_enabled, py)
    } else {
        let cfg_raw = std::fs::read_to_string(config_path_in(root)).map_err(|_| "Wan 2.2 TI2V-5B model is not installed yet. Click Download Model first.".to_string())?;
        let cfg: SidecarConfig = serde_json::from_str(&cfg_raw).map_err(|e| format!("corrupt ai-video config.json: {e}"))?;
        let py = cfg
            .python_exe
            .filter(|p| !p.trim().is_empty())
            .or_else(|| detect_python_executable(root))
            .ok_or_else(|| "Python runtime not found in <data_dir>/ai-video/. Re-run Download Model or connect a Custom Local Endpoint.".to_string())?;
        (cfg.backend, cfg.memory_offload, py)
    };

    let runner = runner_script_path_in(root);
    if let Some(parent) = runner.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if !runner.is_file() || opts.dry_run {
        std::fs::write(&runner, SIDECAR_RUNNER_PY).map_err(|e| format!("restore runner.py: {e}"))?;
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
    }

    let started_at = web_time::Instant::now();
    update_generation_progress(state, prog, 0, params.steps, started_at, opts.est_total);

    let mut cmd = Command::new(&python_exe);
    cmd.arg(&runner)
        .args(["--mode", params.mode.as_id()])
        .args(["--prompt", &params.prompt])
        .args(["--negative-prompt", &params.negative_prompt])
        .args(["--width", &params.width.to_string()])
        .args(["--height", &params.height.to_string()])
        .args(["--frames", &params.frames.to_string()])
        .args(["--steps", &params.steps.to_string()])
        .args(["--seed", &params.seed.to_string()])
        .args(["--backend", backend.as_id()])
        .arg("--model-dir")
        .arg(weights_dir_in(root))
        .arg("--lora-dir")
        .arg(loras_dir_in(root))
        .args(["--camera", params.camera.as_id()])
        .args(["--style", params.style_preset.as_id()])
        .arg("--output")
        .arg(out_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if opts.dry_run {
        cmd.arg("--dry-run");
    }
    if memory_offload || assessment.offload_enabled {
        cmd.arg("--offload");
    }
    if params.mode == VideoGenMode::ImageToVideo
        && let Some(ref img) = params.reference_image
        && !img.trim().is_empty()
    {
        cmd.args(["--image", img]);
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().map_err(|e| format!("failed to launch Wan 2.2 runner ({python_exe}): {e}"))?;
    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(std::result::Result::ok) {
            if prog.cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Cancelled".into());
            }
            if let Some((step, total, _stage)) = parse_runner_step_line(&line) {
                update_generation_progress(state, prog, step, total, started_at, opts.est_total);
            }
        }
    }

    let output = child.wait_with_output().map_err(|e| format!("wait for Wan 2.2 runner: {e}"))?;
    if prog.cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let msg = if stderr.is_empty() { format!("Wan 2.2 runner exited with {}", output.status) } else { stderr };
        return Err(msg);
    }
    if !out_path.is_file() {
        return Err(format!("Runner completed without producing {}", out_path.display()));
    }

    update_generation_progress(state, prog, params.steps, params.steps, started_at, Duration::ZERO);
    Ok(out_path.to_path_buf())
}

// ---------------------------------------------------------------------------
// 6. Session Polling & Engine Commands
// ---------------------------------------------------------------------------

/// Poll finished AI Video Gen background jobs from [`Session::poll_persistence`].
pub fn poll(s: &mut Session) {
    let mut i = 0;
    while i < s.ai_video_gen_jobs.len() {
        let job_id = s.ai_video_gen_jobs[i].job;
        let finished = s.jobs.iter().find(|j| j.id == job_id).is_none_or(|j| j.progress.finished.load(Ordering::Relaxed));
        if !finished {
            i += 1;
            continue;
        }
        let pj = s.ai_video_gen_jobs.remove(i);
        let produced = lock(&pj.result_path).take();
        if let Some(path) = produced {
            let mut st = lock(&s.ai_video_gen_state);
            st.last_output_path = Some(path.clone());
            st.status = VideoGenStatus::Ready;
            st.last_error = None;
            st.active_job_id = None;
            drop(st);
            s.toast(format!("AI Video Gen complete: {path}"));
        } else {
            let mut st = lock(&s.ai_video_gen_state);
            if st.active_job_id == Some(job_id) {
                st.active_job_id = None;
            }
            if pj.is_download && is_runtime_installed() {
                st.status = VideoGenStatus::Ready;
            }
        }
    }
}

fn status_cmd(s: &mut Session, _p: &Value) -> Result<Value> {
    let profile = GpuProfile::detect();
    let assessment = classify_hardware(&profile);
    let status = current_status(s);
    let rt = lock(&s.ai_video_gen_state).clone();
    Ok(json!({
        "hardware": assessment,
        "status": status,
        "installed": is_runtime_installed(),
        "dataDir": ai_video_dir().map(|d| d.to_string_lossy().into_owned()),
        "lastOutputPath": rt.last_output_path,
        "lastError": rt.last_error,
        "approxSizeLabel": MODEL_APPROX_SIZE_LABEL,
        "approxTotalBytes": MODEL_APPROX_TOTAL_BYTES,
    }))
}

fn download_cmd(s: &mut Session, _p: &Value) -> Result<Value> {
    let root = ai_video_dir().ok_or_else(|| EngineError::Other("Could not determine Orpheus local data directory".into()))?;
    if is_runtime_installed_in(&root) {
        lock(&s.ai_video_gen_state).status = VideoGenStatus::Ready;
        return Ok(json!({ "installed": true, "dataDir": root.to_string_lossy() }));
    }

    #[cfg(target_arch = "wasm32")]
    {
        return Err(EngineError::Other("AI Video Gen downloads are unavailable on wasm32".into()));
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let profile = GpuProfile::detect();
        let assessment = classify_hardware(&profile);
        let id = next_job_id(s);
        let prog = Arc::new(Progress::default());
        prog.total.store(MODEL_APPROX_TOTAL_BYTES, Ordering::Relaxed);
        *lock(&prog.status) = "Preparing Wan 2.2 TI2V-5B download…".into();

        let result_slot: Arc<Mutex<Option<std::result::Result<Report, String>>>> = Arc::default();
        s.jobs.push(Job { id, label: "Download Wan 2.2 TI2V-5B".into(), progress: prog.clone(), result: result_slot.clone() });
        let out_slot: Arc<Mutex<Option<String>>> = Arc::default();
        s.ai_video_gen_jobs.push(PendingVideoGenJob { job: id, is_download: true, result_path: out_slot });

        let rt_state = s.ai_video_gen_state.clone();
        {
            let mut st = lock(&rt_state);
            st.active_job_id = Some(id);
            st.last_error = None;
            st.status = VideoGenStatus::Downloading {
                downloaded_bytes: 0,
                total_bytes: MODEL_APPROX_TOTAL_BYTES,
                stage: "Preparing runtime".into(),
            };
        }

        let prog_bg = prog.clone();
        let res_bg = result_slot.clone();
        let state_bg = rt_state.clone();
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| provision_sidecar_blocking(&root, &assessment, &state_bg, &prog_bg)))
                .unwrap_or_else(|_| Err("Unexpected panic during Wan 2.2 provisioning".into()));
            match outcome {
                Ok(()) => {
                    *lock(&prog_bg.status) = "Wan 2.2 TI2V-5B Ready".into();
                    *lock(&res_bg) = Some(Ok(Report { frames: 1, ..Default::default() }));
                }
                Err(e) => {
                    let mut st = lock(&state_bg);
                    if e == "Cancelled" {
                        st.status = if is_runtime_installed_in(&root) { VideoGenStatus::Ready } else { VideoGenStatus::NotInstalled };
                    } else {
                        st.status = VideoGenStatus::Error(e.clone());
                        st.last_error = Some(e.clone());
                    }
                    *lock(&prog_bg.error) = Some(e.clone());
                    *lock(&res_bg) = Some(Err(e));
                }
            }
            prog_bg.finished.store(true, Ordering::Relaxed);
        });

        Ok(json!({ "job": id, "installed": false, "dataDir": ai_video_dir().map(|d| d.to_string_lossy().into_owned()) }))
    }
}

fn parse_video_gen_params(p: &Value) -> Result<VideoGenParams> {
    let cmd = "ai.videoGenGenerate";
    let mode = str_p(p, "mode").and_then(VideoGenMode::from_str_param).unwrap_or(VideoGenMode::TextToVideo);
    let prompt = str_p(p, "prompt").unwrap_or("").trim().to_string();
    if prompt.is_empty() && mode == VideoGenMode::TextToVideo {
        return Err(bad(cmd, "prompt must not be empty"));
    }
    let negative_prompt = str_p(p, "negativePrompt").unwrap_or(DEFAULT_NEGATIVE_PROMPT).trim().to_string();
    let res_preset = str_p(p, "resolution").and_then(VideoResolutionPreset::from_str_param).unwrap_or(VideoResolutionPreset::Wide832x480);
    let (def_w, def_h) = res_preset.dimensions();
    let width = p.get("width").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(def_w).clamp(256, 1920);
    let height = p.get("height").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(def_h).clamp(256, 1920);
    let duration_sec = p.get("durationSec").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(5);
    let frames = p
        .get("frames")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or_else(|| VideoDurationPreset::from_seconds(duration_sec).frames())
        .clamp(17, 161);
    let steps = p.get("steps").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).unwrap_or(DEFAULT_STEPS).clamp(MIN_STEPS, MAX_STEPS);
    let seed = p.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let reference_image = str_p(p, "referenceImage").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    if mode == VideoGenMode::ImageToVideo && reference_image.is_none() {
        return Err(bad(cmd, "referenceImage is required in Image-to-Video mode"));
    }
    let style_preset = str_p(p, "stylePreset").and_then(VideoStylePreset::from_str_param).unwrap_or_default();
    let camera = str_p(p, "camera").and_then(VideoCameraPreset::from_str_param).unwrap_or_default();

    Ok(VideoGenParams { mode, prompt, negative_prompt, width, height, frames, steps, seed, reference_image, style_preset, camera })
}

fn is_dry_run_requested(p: &Value) -> bool {
    bool_p(p, "dryRun").unwrap_or(false) || is_dry_run_env()
}

fn generate_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let params = parse_video_gen_params(p)?;
    let custom_endpoint = str_p(p, "customEndpoint").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    let use_custom = bool_p(p, "useCustomEndpoint").unwrap_or(custom_endpoint.is_some());
    let dry_run = is_dry_run_requested(p);

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (params, custom_endpoint, use_custom, dry_run);
        return Err(EngineError::Other("AI Video Gen is unavailable on wasm32".into()));
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let root = ai_video_dir().ok_or_else(|| EngineError::Other("Could not determine Orpheus local data directory".into()))?;
        let endpoint_active = if use_custom { custom_endpoint } else { None };
        if endpoint_active.is_none() && !dry_run && !is_runtime_installed_in(&root) {
            return Err(EngineError::Other("Wan 2.2 TI2V-5B is not installed yet. Click Download Model (~11.5 GB) or enable a Custom Local Endpoint.".into()));
        }

        let profile = GpuProfile::detect();
        let assessment = classify_hardware(&profile);
        let est_total = estimate_render_time(&profile, &params);
        let ts = crate::autosave::unix_now();
        let out_path = outputs_dir_in(&root).join(format!("wan22_{ts}_{}.mp4", params.seed));

        let id = next_job_id(s);
        let prog = Arc::new(Progress::default());
        prog.total.store(u64::from(params.steps), Ordering::Relaxed);
        *lock(&prog.status) = format!("Step 0/{} — {}", params.steps, format_remaining_eta(est_total));

        let result_slot: Arc<Mutex<Option<std::result::Result<Report, String>>>> = Arc::default();
        s.jobs.push(Job { id, label: "AI Video Gen (Wan 2.2)".into(), progress: prog.clone(), result: result_slot.clone() });
        let out_slot: Arc<Mutex<Option<String>>> = Arc::default();
        s.ai_video_gen_jobs.push(PendingVideoGenJob { job: id, is_download: false, result_path: out_slot.clone() });

        let rt_state = s.ai_video_gen_state.clone();
        {
            let mut st = lock(&rt_state);
            st.active_job_id = Some(id);
            st.last_error = None;
            st.status = VideoGenStatus::Generating { current_step: 0, total_steps: params.steps, elapsed: Duration::ZERO };
        }

        let prog_bg = prog.clone();
        let res_bg = result_slot.clone();
        let state_bg = rt_state.clone();
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Some(ref url) = endpoint_active {
                    generate_via_custom_endpoint_blocking(url, &params, &out_path, &state_bg, &prog_bg, est_total)
                } else {
                    generate_via_local_sidecar_blocking(&root, &assessment, &params, &out_path, &state_bg, &prog_bg, SidecarRunOpts { est_total, dry_run })
                }
            }))
            .unwrap_or_else(|_| Err("Unexpected panic during Wan 2.2 video generation".into()));

            match outcome {
                Ok(final_path) => {
                    let path_str = final_path.to_string_lossy().into_owned();
                    *lock(&out_slot) = Some(path_str.clone());
                    let mut st = lock(&state_bg);
                    st.last_output_path = Some(path_str);
                    st.status = VideoGenStatus::Ready;
                    st.last_error = None;
                    *lock(&prog_bg.status) = "Video ready".into();
                    *lock(&res_bg) = Some(Ok(Report { frames: u64::from(params.frames), ..Default::default() }));
                }
                Err(e) => {
                    let mut st = lock(&state_bg);
                    if e == "Cancelled" {
                        st.status = if is_runtime_installed_in(&root) { VideoGenStatus::Ready } else { VideoGenStatus::NotInstalled };
                    } else {
                        st.status = VideoGenStatus::Error(e.clone());
                        st.last_error = Some(e.clone());
                    }
                    *lock(&prog_bg.error) = Some(e.clone());
                    *lock(&res_bg) = Some(Err(e));
                }
            }
            prog_bg.finished.store(true, Ordering::Relaxed);
        });

        Ok(json!({
            "job": id,
            "estimatedSeconds": est_total.as_secs(),
            "estimatedLabel": format_render_time(est_total),
        }))
    }
}

fn capture_playhead_cmd(s: &mut Session, _p: &Value) -> Result<Value> {
    let img = s.try_render_program_at(1.0, s.playhead())?;
    let bytes = filmcraft_export::still::encode(&img, filmcraft_export::still::StillFormat::Png, 8).map_err(|e| EngineError::Other(e.to_string()))?;
    let dir = crate::private_temp_dir().map_err(|e| EngineError::Other(format!("temp folder: {e}")))?;
    let ts = crate::autosave::unix_now();
    let rev = s.revision;
    let t = s.playhead().0;
    let path = dir.join(format!("orpheus_i2v_playhead_{ts}_{rev}_{t}.png"));
    let path_str = path.to_string_lossy().into_owned();
    s.services.write_file(&path_str, &bytes).map_err(|e| EngineError::Other(format!("write playhead frame: {e}")))?;
    s.toast("Captured playhead frame for Image-to-Video");
    Ok(json!({ "path": path_str, "width": img.w, "height": img.h }))
}

fn insert_at_playhead_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "ai.videoGenInsertAtPlayhead";
    let path = str_p(p, "path")
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .or_else(|| lock(&s.ai_video_gen_state).last_output_path.clone())
        .ok_or_else(|| bad(cmd, "no generated video path available"))?;

    let playhead = s.playhead();
    let (item_id, placed) = s.edit_group("Insert AI Generated Video", |s| {
        let imp = s.execute("file.import", json!({ "paths": [path] }))?;
        let item_id = imp
            .get("items")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_u64)
            .ok_or_else(|| EngineError::Other("Failed to import generated video into project".into()))?;
        let placed = s.execute("timeline.place", json!({ "item": item_id, "time": playhead.0 }))?;
        Ok((item_id, placed))
    })?;

    s.toast("Inserted AI-generated video at playhead");
    Ok(json!({ "item": item_id, "time": playhead.0, "placed": placed }))
}

fn enhance_prompt_cmd(_s: &mut Session, p: &Value) -> Result<Value> {
    let raw = str_p(p, "prompt").unwrap_or("");
    let style = str_p(p, "stylePreset").and_then(VideoStylePreset::from_str_param).unwrap_or_default();
    let mode = str_p(p, "mode").and_then(VideoGenMode::from_str_param).unwrap_or_default();
    let camera = str_p(p, "camera").and_then(VideoCameraPreset::from_str_param).unwrap_or_default();
    let llm_url = str_p(p, "llmUrl").filter(|v| !v.trim().is_empty());
    let out = enhance_video_prompt_with_llm_and_camera(raw, style, mode, camera, llm_url);
    serde_json::to_value(out).map_err(|e| EngineError::Other(e.to_string()))
}

fn test_endpoint_cmd(_s: &mut Session, p: &Value) -> Result<Value> {
    let url = str_p(p, "url").unwrap_or(DEFAULT_CUSTOM_ENDPOINT);
    match probe_custom_endpoint(url) {
        Ok(msg) => Ok(json!({ "ok": true, "message": msg })),
        Err(err) => Ok(json!({ "ok": false, "message": err })),
    }
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "ai.videoGenStatus",
            label: "AI Video Gen Status",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: status_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.videoGenDownload",
            label: "Download Wan 2.2 TI2V-5B Model",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: download_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.videoGenGenerate",
            label: "Generate AI Video",
            menu: &[],
            shortcut: None,
            params: r#"{"mode":"t2v|i2v"?,"prompt":str,"negativePrompt":str?,"resolution":"720x480|832x480|480x832|1280x720"?,"durationSec":3|5?,"steps":15..30?,"seed":u64?,"referenceImage":str?,"stylePreset":str?,"useCustomEndpoint":bool?,"customEndpoint":str?}"#,
            enabled: always,
            run: generate_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.videoGenCapturePlayhead",
            label: "Capture Playhead Frame for AI Video",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: has_seq,
            run: capture_playhead_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.videoGenInsertAtPlayhead",
            label: "Insert AI Video at Playhead",
            menu: &[],
            shortcut: None,
            params: r#"{"path":str?}"#,
            enabled: has_seq,
            run: insert_at_playhead_cmd,
            journal: true,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.videoGenEnhancePrompt",
            label: "Enhance AI Video Prompt",
            menu: &[],
            shortcut: None,
            params: r#"{"prompt":str,"stylePreset":str?,"mode":"t2v|i2v"?,"llmUrl":str?}"#,
            enabled: always,
            run: enhance_prompt_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "ai.videoGenTestEndpoint",
            label: "Test AI Video Local Endpoint",
            menu: &[],
            shortcut: None,
            params: r#"{"url":str}"#,
            enabled: always,
            run: test_endpoint_cmd,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}

// ---------------------------------------------------------------------------
// 7. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(vendor: GpuVendor, name: Option<&str>, vram_mb: u64, ram_mb: u64, discrete: bool) -> GpuProfile {
        GpuProfile {
            vendor,
            name: name.map(str::to_string),
            vram_mb,
            system_ram_mb: ram_mb,
            is_discrete: discrete,
            cpu_cores: 12,
        }
    }

    #[test]
    fn gpu_classification_green_yellow_red() {
        // Green: NVIDIA >= 12 GB VRAM (CUDA)
        let rtx_4080 = profile(GpuVendor::Nvidia, Some("RTX 4080"), 16_384, 32_768, true);
        let a_4080 = classify_hardware(&rtx_4080);
        assert_eq!(a_4080.compatibility, HardwareCompatibility::Optimal);
        assert_eq!(a_4080.backend, ComputeBackend::Cuda);
        assert!(!a_4080.offload_enabled);

        let rtx_3060 = profile(GpuVendor::Nvidia, Some("RTX 3060"), 12_288, 16_384, true);
        let a_3060 = classify_hardware(&rtx_3060);
        assert_eq!(a_3060.compatibility, HardwareCompatibility::Optimal);
        assert_eq!(a_3060.backend, ComputeBackend::Cuda);
        assert!(a_3060.offload_enabled);

        // Green: AMD >= 16 GB VRAM (ROCm/DirectML)
        let rx_7900 = profile(GpuVendor::Amd, Some("RX 7900 XT"), 20_480, 32_768, true);
        let a_7900 = classify_hardware(&rx_7900);
        assert_eq!(a_7900.compatibility, HardwareCompatibility::Optimal);
        assert!(!a_7900.offload_enabled);

        // Yellow: AMD RX 6700 XT 12 GB + 32 GB RAM -> DirectML offload with clear ~10-20 min note
        let rx_6700xt = profile(GpuVendor::Amd, Some("RX 6700 XT"), 12_272, 32_768, true);
        let a_6700 = classify_hardware(&rx_6700xt);
        assert_eq!(a_6700.compatibility, HardwareCompatibility::Supported);
        assert!(a_6700.offload_enabled);
        assert!(a_6700.sub_label.as_deref().unwrap_or("").contains("offload"));
        assert!(a_6700.detail_tooltip.contains("10–20 min"));

        // Yellow: NVIDIA 8 GB VRAM with offload
        let rtx_3070 = profile(GpuVendor::Nvidia, Some("RTX 3070"), 8_192, 16_384, true);
        let a_3070 = classify_hardware(&rtx_3070);
        assert_eq!(a_3070.compatibility, HardwareCompatibility::Supported);
        assert_eq!(a_3070.backend, ComputeBackend::Cuda);
        assert!(a_3070.offload_enabled);

        // Red: AMD 12 GB with only 16 GB RAM (below 24 GB offload requirement)
        let rx_low_ram = profile(GpuVendor::Amd, Some("RX 6700 XT"), 12_272, 16_384, true);
        assert_eq!(classify_hardware(&rx_low_ram).compatibility, HardwareCompatibility::Unsupported);

        // Red: < 8 GB VRAM
        let gtx_1660 = profile(GpuVendor::Nvidia, Some("GTX 1660"), 6_144, 32_768, true);
        assert_eq!(classify_hardware(&gtx_1660).compatibility, HardwareCompatibility::Unsupported);

        // Red: CPU-only / integrated GPU
        let cpu_only = profile(GpuVendor::None, None, 0, 32_768, false);
        let a_cpu = classify_hardware(&cpu_only);
        assert_eq!(a_cpu.compatibility, HardwareCompatibility::Unsupported);
        assert_eq!(a_cpu.backend, ComputeBackend::Cpu);
    }

    #[test]
    fn estimate_render_time_across_tiers_resolutions_durations_and_modes() {
        let base_t2v = VideoGenParams {
            mode: VideoGenMode::TextToVideo,
            width: 832,
            height: 480,
            frames: 81,
            steps: 25,
            ..Default::default()
        };

        // NVIDIA >= 16 GB: 2.5 * 25 * 1.10 = 68.75 -> 69s
        let nv16 = profile(GpuVendor::Nvidia, Some("RTX 4090"), 24_576, 65_536, true);
        assert_eq!(estimate_render_time(&nv16, &base_t2v), Duration::from_secs(69));

        // NVIDIA 8-12 GB: 6.0 * 25 * 1.10 = 165s
        let nv12 = profile(GpuVendor::Nvidia, Some("RTX 3060"), 12_288, 32_768, true);
        assert_eq!(estimate_render_time(&nv12, &base_t2v), Duration::from_secs(165));

        // AMD DirectML RX 6700 XT 12 GB + 32 GB RAM: 36.0 * 25 = 900s (15 min) * 1.10 = 990s (T2V)
        let rx6700 = profile(GpuVendor::Amd, Some("RX 6700 XT"), 12_272, 32_768, true);
        assert_eq!(estimate_render_time(&rx6700, &base_t2v), Duration::from_secs(990));

        // I2V adds +12s fixed VAE overhead instead of +10%: 900 + 12 = 912s
        let base_i2v = VideoGenParams { mode: VideoGenMode::ImageToVideo, ..base_t2v.clone() };
        assert_eq!(estimate_render_time(&rx6700, &base_i2v), Duration::from_secs(912));

        // AMD 8 GB DirectML: 65.0 * 25 * 1.10 = 1787.5 -> 1788s (~29m 48s)
        let rx8 = profile(GpuVendor::Amd, Some("RX 6600"), 8_192, 32_768, true);
        assert_eq!(estimate_render_time(&rx8, &base_t2v), Duration::from_secs(1788));

        // CPU-only: 240.0 * 25 * 1.10 = 6600s (~110 min)
        let cpu = profile(GpuVendor::None, None, 0, 16_384, false);
        assert_eq!(estimate_render_time(&cpu, &base_t2v), Duration::from_secs(6600));

        // Vertical 480x832 equals 832x480 (1.0x pixel count)
        let vertical = VideoGenParams { width: 480, height: 832, ..base_t2v.clone() };
        assert_eq!(estimate_render_time(&rx6700, &vertical), estimate_render_time(&rx6700, &base_t2v));

        // 720x480 is ~0.865x faster than 832x480
        let sd = VideoGenParams { width: 720, height: 480, ..base_t2v.clone() };
        assert!(estimate_render_time(&rx6700, &sd) < estimate_render_time(&rx6700, &base_t2v));

        // 1280x720 is ~2.308x slower than 832x480
        let hd = VideoGenParams { width: 1280, height: 720, ..base_t2v.clone() };
        let ratio = estimate_render_time(&rx6700, &hd).as_secs_f64() / estimate_render_time(&rx6700, &base_t2v).as_secs_f64();
        assert!((ratio - (1280.0 * 720.0) / (832.0 * 480.0)).abs() < 0.02);

        // 3s (49 frames) is ~0.605x of 5s (81 frames)
        let short3s = VideoGenParams { frames: 49, ..base_t2v.clone() };
        let dur_ratio = estimate_render_time(&rx6700, &short3s).as_secs_f64() / estimate_render_time(&rx6700, &base_t2v).as_secs_f64();
        assert!((dur_ratio - (49.0 / 81.0)).abs() < 0.02);

        // Fast (Turbo LoRA, 6 steps) on RX 6700 XT (~36s/step * 6 * 1.10 = 238s ≈ 3m 58s, ~4.16x faster than 25 steps)
        let fast_t2v = VideoGenParams { steps: 6, ..base_t2v.clone() };
        let fast_dur = estimate_render_time(&rx6700, &fast_t2v);
        assert_eq!(fast_dur, Duration::from_secs(238));
        assert!(fast_dur.as_secs() * 4 <= estimate_render_time(&rx6700, &base_t2v).as_secs());

        // Formatting
        assert_eq!(format_render_time(Duration::from_secs(45)), "~45 sec");
        assert_eq!(format_render_time(Duration::from_secs(912)), "~15 min 12 sec");
    }

    #[test]
    fn enhance_video_prompt_and_clarifying_questions() {
        // Minimal prompt lacks camera, lighting, and speed -> all 3 clarifying questions returned
        let res = enhance_video_prompt("a wolf walking through a forest with heavy film grain", VideoStylePreset::CinematicMoody, VideoGenMode::TextToVideo);
        assert!(!res.used_llm);
        assert_eq!(res.negative_prompt, DEFAULT_NEGATIVE_PROMPT);
        assert!(res.enhanced_prompt.contains("wolf walking through a forest"));
        assert!(!res.enhanced_prompt.to_ascii_lowercase().contains("heavy film grain"));
        assert_eq!(res.clarifying_questions.len(), 3);
        assert_eq!(res.clarifying_questions[0].dimension, ClarifyingDimension::CameraMotion);
        assert_eq!(res.clarifying_questions[1].dimension, ClarifyingDimension::Lighting);
        assert_eq!(res.clarifying_questions[2].dimension, ClarifyingDimension::Pacing);

        // Prompt that already specifies camera, lighting, and pacing -> 0 clarifying questions
        let rich = enhance_video_prompt(
            "slow tracking shot of a runner at golden hour in slow motion",
            VideoStylePreset::ActionDynamic,
            VideoGenMode::TextToVideo,
        );
        assert!(rich.clarifying_questions.is_empty());

        // Image-to-Video uses motion-only phrasing
        let i2v = enhance_video_prompt("wind blows through trees", VideoStylePreset::SubtleMotionI2v, VideoGenMode::ImageToVideo);
        assert!(i2v.enhanced_prompt.starts_with("Animate the reference frame"));
        assert_eq!(i2v.negative_prompt, DEFAULT_NEGATIVE_PROMPT);

        // CyberNeon and EerieMist presets produce distinct lighting descriptors
        let cyber = enhance_video_prompt("a sleek sports car driving down a boulevard", VideoStylePreset::CyberNeon, VideoGenMode::TextToVideo);
        assert!(cyber.enhanced_prompt.contains("neon"));
        let mist = enhance_video_prompt("an abandoned lighthouse on a cliff", VideoStylePreset::EerieMist, VideoGenMode::TextToVideo);
        assert!(mist.enhanced_prompt.contains("mist"));

        // Applying a clarifying chip appends cleanly without duplicating
        let updated = apply_clarifying_chip("a wolf walking", "smooth slow camera zoom-in");
        assert_eq!(updated, "a wolf walking, smooth slow camera zoom-in");
        let dedup = apply_clarifying_chip(&updated, "smooth slow camera zoom-in");
        assert_eq!(dedup, updated);
    }

    #[test]
    fn parse_runner_step_lines_handles_json_and_text() {
        assert_eq!(parse_runner_step_line(r#"{"step": 5, "total": 25, "stage": "Denoising"}"#), Some((5, 25, Some("Denoising".into()))));
        assert_eq!(parse_runner_step_line("Denoising Step 12/25 ..."), Some((12, 25, None)));
        assert_eq!(parse_runner_step_line("random log line"), None);
    }

    #[test]
    fn capture_playhead_frame_writes_valid_png() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let res = s.execute("ai.videoGenCapturePlayhead", json!({})).unwrap();
        let path = res["path"].as_str().expect("path returned");
        let bytes = std::fs::read(path).expect("png readable");
        assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
        let _ = std::fs::remove_file(path);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn dry_run_end_to_end_generates_mp4_and_inserts_at_playhead() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        if detect_python_executable(root).is_none() {
            eprintln!("skipping dry_run_end_to_end_generates_mp4_and_inserts_at_playhead: python not on PATH");
            return;
        }
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_err()
        {
            eprintln!("skipping dry_run_end_to_end_generates_mp4_and_inserts_at_playhead: ffmpeg not on PATH");
            return;
        }

        let profile = profile(GpuVendor::Amd, Some("RX 6700 XT"), 12_272, 32_768, true);
        let assessment = classify_hardware(&profile);
        let params = VideoGenParams {
            mode: VideoGenMode::TextToVideo,
            prompt: "a black cat walking down a rainy neon street".into(),
            width: 832,
            height: 480,
            frames: 49,
            steps: 6,
            seed: 12345,
            style_preset: VideoStylePreset::CinematicMoody,
            camera: VideoCameraPreset::DroneOrbit,
            ..Default::default()
        };
        let out_mp4 = outputs_dir_in(root).join("dry_run_test.mp4");
        let rt_state = Arc::new(Mutex::new(VideoGenRuntimeState::default()));
        let prog = Arc::new(Progress::default());
        let est = estimate_render_time(&profile, &params);

        let generated = generate_via_local_sidecar_blocking(root, &assessment, &params, &out_mp4, &rt_state, &prog, SidecarRunOpts { est_total: est, dry_run: true })
            .expect("dry-run runner.py should succeed");
        assert!(generated.is_file(), "generated MP4 must exist on disk");
        let meta = std::fs::metadata(&generated).expect("mp4 metadata");
        assert!(meta.len() > 1024, "generated MP4 must be non-empty");
        assert_eq!(prog.done.load(Ordering::Relaxed), 6);
        assert_eq!(prog.total.load(Ordering::Relaxed), 6);

        let mut s = Session::default();
        s.execute("file.newSequence", json!({ "name": "DryRunSeq" })).unwrap();
        let seq_id = s.state.active_sequence.unwrap();
        let before_clips = s.project.sequence(seq_id).unwrap().video_tracks[0].items.len();

        let insert_res = s
            .execute("ai.videoGenInsertAtPlayhead", json!({ "path": generated.to_string_lossy() }))
            .expect("insert generated MP4 at playhead");
        assert!(insert_res["item"].as_u64().is_some());
        let after_clips = s.project.sequence(seq_id).unwrap().video_tracks[0].items.len();
        assert_eq!(after_clips, before_clips + 1);
    }
}
