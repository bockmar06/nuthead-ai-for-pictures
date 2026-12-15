//! Standalone photo backend: RAW decode/probe, burst/blink/sharpness culling,
//! FLUX.2-klein-4B + SCUNet CoreML + piecewise 65^3 CIE Lab reference transfer,
//! click-only RAW support updates, and runtime ETA learning.

use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};

use crate::models::{BrollSourceEntry, PhotoConfig, ProgressEvent};
use crate::settings;

pub type JobProgressFn = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

pub const FLUX2_DIFFUSION_FILE: &str = "flux-2-klein-4b-Q4_0.gguf";
pub const FLUX2_LLM_FILE: &str = "Qwen3-4B-Q4_K_M.gguf";
pub const FLUX2_VAE_FILE: &str = "flux2-vae.safetensors";

const FLUX2_COMPONENTS: [(&str, &str, u64); 3] = [
    (
        FLUX2_DIFFUSION_FILE,
        "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf",
        1_000_000_000,
    ),
    (
        FLUX2_LLM_FILE,
        "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        1_000_000_000,
    ),
    (
        FLUX2_VAE_FILE,
        "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/vae/diffusion_pytorch_model.safetensors",
        50_000_000,
    ),
];

// ==================== RESOURCE LOCATORS ====================

fn bundle_resources_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let contents = exe.parent()?.parent()?;
    let res = contents.join("Resources");
    res.is_dir().then_some(res)
}

pub fn find_bundled_runtime_dir() -> Option<PathBuf> {
    if let Some(res) = bundle_resources_dir() {
        let rt = res.join("runtime");
        if rt.is_dir() {
            return Some(rt);
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("../bundle-runtime");
    if dev.is_dir() {
        return Some(dev);
    }
    None
}

pub fn find_bundled_python() -> Option<PathBuf> {
    let rt = find_bundled_runtime_dir()?;
    let py = rt.join("python/bin/python3");
    py.is_file().then_some(py)
}

pub fn find_algorithms_dir() -> Option<PathBuf> {
    if let Some(res) = bundle_resources_dir() {
        let alg = res.join("algorithms");
        if alg.join("adapter.py").is_file() {
            return Some(alg);
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../algorithms");
    dev.join("adapter.py").is_file().then_some(dev)
}

fn find_denoise_model() -> Option<PathBuf> {
    if let Some(res) = bundle_resources_dir() {
        let bundled = res.join("algorithms/models/photo_denoise.mlmodelc");
        if bundled.is_dir() {
            return Some(bundled);
        }
    }
    let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("../bundle-models/photo_denoise.mlmodelc");
    if dev.is_dir() {
        return Some(dev);
    }
    None
}

// ==================== LIGHTWEIGHT PHOTO ETA LEARNING ====================

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Ewma {
    value: f64,
    samples: u32,
}

impl Ewma {
    const fn seed(value: f64) -> Self {
        Self { value, samples: 0 }
    }
    fn add(&mut self, sample: f64) {
        if !sample.is_finite() {
            return;
        }
        let alpha = (1.0 / (self.samples as f64 + 1.5)).max(0.3);
        self.value += alpha * (sample - self.value);
        self.samples = self.samples.saturating_add(1).min(100_000);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct PhotoEtaStats {
    flux_speed: Ewma,
    cull_speed: Ewma,
}

impl Default for PhotoEtaStats {
    fn default() -> Self {
        Self {
            flux_speed: Ewma::seed(1.0),
            cull_speed: Ewma::seed(1.0),
        }
    }
}

static ETA_LOCK: Lazy<std::sync::Mutex<PhotoEtaStats>> =
    Lazy::new(|| std::sync::Mutex::new(load_eta_stats()));

fn eta_stats_file() -> PathBuf {
    settings::app_support_dir().join("eta_stats.json")
}

fn load_eta_stats() -> PhotoEtaStats {
    std::fs::read_to_string(eta_stats_file())
        .ok()
        .and_then(|s| serde_json::from_str::<PhotoEtaStats>(&s).ok())
        .unwrap_or_default()
}

fn save_eta_stats(st: &PhotoEtaStats) {
    let p = eta_stats_file();
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(data) = serde_json::to_vec_pretty(st) {
        let tmp = p.with_extension("json.tmp");
        if std::fs::write(&tmp, data).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
}

pub fn photo_speed(engine: &str) -> f64 {
    let guard = ETA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let val = if engine == "flux2_local" {
        guard.flux_speed.value
    } else {
        guard.cull_speed.value
    };
    val.clamp(0.25, 4.0)
}

pub fn learn_photo_speed(engine: &str, actual_secs: f64, unscaled_secs: f64) {
    if unscaled_secs < 1.0 || actual_secs < 0.5 || !actual_secs.is_finite() {
        return;
    }
    let ratio = (actual_secs / unscaled_secs).clamp(0.25, 4.0);
    let mut guard = ETA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if engine == "flux2_local" {
        guard.flux_speed.add(ratio);
    } else {
        guard.cull_speed.add(ratio);
    }
    save_eta_stats(&guard);
}

// ==================== MODEL PATHS & RUNTIME ====================

fn model_dir_pointer_file() -> PathBuf {
    settings::app_support_dir().join("models/flux2-dir.txt")
}

pub fn default_photo_models_dir() -> PathBuf {
    settings::app_support_dir().join("models/flux2-klein-4b")
}

pub fn active_photo_models_dir() -> PathBuf {
    if let Ok(raw) = std::fs::read_to_string(model_dir_pointer_file()) {
        let p = PathBuf::from(raw.trim());
        if !raw.trim().is_empty() && p.is_dir() {
            return p;
        }
    }
    let own = default_photo_models_dir();
    if flux2_weights_present(&own) {
        return own;
    }
    // Reuse weights already downloaded by the full Nuthead AI app when present on the same Mac.
    if let Some(shared_root) = dirs::data_dir() {
        let shared = shared_root.join("Nuthead AI/models/flux2-klein-4b");
        if shared.is_dir() && flux2_weights_present(&shared) {
            return shared;
        }
    }
    own
}

pub fn raw_overrides_dir() -> PathBuf {
    settings::app_support_dir().join("raw-overrides")
}

struct PhotoRuntime {
    python: PathBuf,
    adapter: PathBuf,
    extra_lib_dir: Option<PathBuf>,
    extra_models_dir: Option<PathBuf>,
    sd_cli: Option<PathBuf>,
    raw_decode: Option<PathBuf>,
    vision_masks: Option<PathBuf>,
    denoise_bin: Option<PathBuf>,
    denoise_model: Option<PathBuf>,
}


fn global_perf_mode_path() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("Nuthead AI").join("photo-perf-mode.json"))
}

pub fn get_photo_perf_mode() -> String {
    if let Some(p) = global_perf_mode_path() {
        if let Ok(txt) = std::fs::read_to_string(&p) {
            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                if v["mode"].as_str() == Some("fast") {
                    return "fast".to_string();
                }
            }
        }
    }
    "normal".to_string()
}

pub fn set_photo_perf_mode(mode: &str, output_dir: Option<&str>) -> Result<String, String> {
    let norm = if mode.trim().eq_ignore_ascii_case("fast") { "fast" } else { "normal" };
    let body = serde_json::json!({ "mode": norm }).to_string();
    if let Some(gp) = global_perf_mode_path() {
        if let Some(parent) = gp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = gp.with_extension("tmp");
        std::fs::write(&tmp, &body).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &gp).map_err(|e| e.to_string())?;
    }
    if let Some(out) = output_dir {
        let trimmed = out.trim();
        if !trimmed.is_empty() {
            let work = PathBuf::from(trimmed).join(".nuthead-work");
            if work.is_dir() {
                let target = work.join("perf_mode.json");
                let tmp = work.join("perf_mode.tmp");
                let _ = std::fs::write(&tmp, &body);
                let _ = std::fs::rename(&tmp, &target);
            }
        }
    }
    Ok(norm.to_string())
}

fn photo_runtime() -> Result<PhotoRuntime, String> {
    let python = find_bundled_python().ok_or("Bundled Python runtime not found.")?;
    let alg_dir = find_algorithms_dir().ok_or("Algorithms directory not found.")?;
    let adapter = alg_dir.join("adapter.py");
    let rt = find_bundled_runtime_dir();
    let sd_cli = rt.as_ref().map(|r| r.join("bin/sd-cli")).filter(|p| p.is_file());
    let raw_decode = rt
        .as_ref()
        .map(|r| r.join("bin/nuthead-raw-decode"))
        .filter(|p| p.is_file());
    let vision_masks = rt
        .as_ref()
        .map(|r| r.join("bin/nuthead-vision-masks"))
        .filter(|p| p.is_file());
    let denoise_bin = rt
        .as_ref()
        .map(|r| r.join("bin/nuthead-photo-denoise"))
        .filter(|p| p.is_file());
    let denoise_model = find_denoise_model();

    let extra_lib_dir = bundle_resources_dir()
        .map(|r| r.join("algorithms/lib"))
        .filter(|p| p.is_dir())
        .or_else(|| {
            let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../bundle-lib");
            d.is_dir().then_some(d)
        });
    let extra_models_dir = bundle_resources_dir()
        .map(|r| r.join("algorithms/models"))
        .filter(|p| p.is_dir())
        .or_else(|| {
            let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../bundle-models");
            d.is_dir().then_some(d)
        });

    Ok(PhotoRuntime {
        python,
        adapter,
        extra_lib_dir,
        extra_models_dir,
        sd_cli,
        raw_decode,
        vision_masks,
        denoise_bin,
        denoise_model,
    })
}

fn find_model_file(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().map(|c| dir.join(c)).find(|p| p.is_file())
}

pub fn flux2_weights_present(dir: &Path) -> bool {
    find_model_file(
        dir,
        &[
            FLUX2_DIFFUSION_FILE,
            "flux-2-klein-4b-Q4_K_M.gguf",
            "flux-2-klein-4b-Q8_0.gguf",
            "flux-2-klein-4b.safetensors",
        ],
    )
    .is_some()
        && find_model_file(dir, &[FLUX2_LLM_FILE, "Qwen3-4B-Q4_0.gguf", "qwen_3_4b.safetensors"]).is_some()
        && find_model_file(
            dir,
            &[FLUX2_VAE_FILE, "diffusion_pytorch_model.safetensors", "flux2_ae.safetensors"],
        )
        .is_some()
}

fn system_ram_gb() -> f64 {
    let out = Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output();
    if let Ok(out) = out {
        if out.status.success() {
            if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                return (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            }
        }
    }
    16.0
}

fn installed_rawpy_override_version(overrides: &Path) -> Option<String> {
    let sp = overrides.join("site-packages");
    if !sp.is_dir() {
        return None;
    }
    let meta = std::fs::read_dir(&sp).ok()?.flatten().find(|e| {
        let n = e.file_name().to_string_lossy().into_owned();
        n.starts_with("rawpy-") && n.ends_with(".dist-info")
    })?;
    let name = meta.file_name().to_string_lossy().into_owned();
    Some(
        name.trim_start_matches("rawpy-")
            .trim_end_matches(".dist-info")
            .to_string(),
    )
}

fn sd_cli_metal_available(sd_cli: &Path) -> bool {
    static METAL_OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *METAL_OK.get_or_init(|| {
        let Ok(out) = Command::new(sd_cli).arg("--list-devices").output() else {
            return false;
        };
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        out.status.success() && combined.contains("MTL")
    })
}

fn free_disk_gb_for(path: &Path) -> f64 {
    let mut probe = path;
    while !probe.exists() {
        let Some(p) = probe.parent() else { break };
        probe = p;
    }
    let Ok(out) = Command::new("/bin/df").arg("-Pk").arg(probe).output() else {
        return 0.0;
    };
    if !out.status.success() {
        return 0.0;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().nth(1) else {
        return 0.0;
    };
    let cols: Vec<&str> = line.split_whitespace().collect();
    if cols.len() >= 4 {
        if let Ok(kb) = cols[3].parse::<u64>() {
            return (kb as f64) / (1024.0 * 1024.0);
        }
    }
    0.0
}

pub fn model_status_sync(offline: bool) -> Value {
    let dir = active_photo_models_dir();
    let rt = find_bundled_runtime_dir();
    let sd_cli_path = rt.as_ref().map(|r| r.join("bin/sd-cli")).filter(|p| p.is_file());
    let sd_cli_ok = sd_cli_path.is_some();
    let raw_decode_ok = rt.as_ref().is_some_and(|r| r.join("bin/nuthead-raw-decode").is_file());
    let vision_masks_ok = rt.as_ref().is_some_and(|r| r.join("bin/nuthead-vision-masks").is_file());
    let neural_denoise_ok = rt
        .as_ref()
        .is_some_and(|r| r.join("bin/nuthead-photo-denoise").is_file())
        && find_denoise_model().is_some();
    let ready = sd_cli_ok && flux2_weights_present(&dir);
    let ram_gb = system_ram_gb();
    let metal_ok = cfg!(target_arch = "aarch64") && sd_cli_path.as_deref().is_some_and(sd_cli_metal_available);
    let ram_ok = ram_gb >= 15.5;
    let free_disk_gb = free_disk_gb_for(&dir);
    let disk_ok = ready || free_disk_gb >= 6.5;
    let model_supported = metal_ok && ram_ok && disk_ok;
    let unsupported_reason: Option<&str> = if !metal_ok {
        Some("gpu")
    } else if !ram_ok {
        Some("ram")
    } else if !disk_ok {
        Some("disk")
    } else {
        None
    };

    let files_info: Vec<Value> = [
        ("diffusion", &[FLUX2_DIFFUSION_FILE, "flux-2-klein-4b-Q4_K_M.gguf", "flux-2-klein-4b-Q8_0.gguf", "flux-2-klein-4b.safetensors"][..]),
        ("llm", &[FLUX2_LLM_FILE, "Qwen3-4B-Q4_0.gguf", "qwen_3_4b.safetensors"][..]),
        ("vae", &[FLUX2_VAE_FILE, "diffusion_pytorch_model.safetensors", "flux2_ae.safetensors"][..]),
    ]
    .iter()
    .map(|(role, cands)| {
        let found = find_model_file(&dir, cands);
        let bytes = found.as_ref().and_then(|p| std::fs::metadata(p).ok().map(|m| m.len())).unwrap_or(0);
        json!({
            "role": role,
            "present": found.is_some(),
            "fileName": found.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| cands[0].to_string()),
            "bytes": bytes,
        })
    })
    .collect();

    let installed_bytes: u64 = files_info.iter().filter_map(|v| v["bytes"].as_u64()).sum();
    let ov = raw_overrides_dir();
    let custom_count = std::fs::read_dir(ov.join("custom"))
        .map(|it| {
            it.flatten()
                .filter(|e| e.path().is_file() && !e.file_name().to_string_lossy().starts_with('.'))
                .count()
        })
        .unwrap_or(0);

    json!({
        "sdCliReady": sd_cli_ok,
        "rawDecodeReady": raw_decode_ok,
        "visionMasksReady": vision_masks_ok,
        "neuralDenoiseReady": neural_denoise_ok,
        "modelReady": ready,
        "modelSupported": model_supported,
        "unsupportedReason": unsupported_reason,
        "freeDiskGb": (free_disk_gb * 10.0).round() / 10.0,
        "modelDir": dir.to_string_lossy(),
        "installedBytes": installed_bytes,
        "expectedTotalBytes": 5_125_000_000u64,
        "license": "Apache-2.0 / MIT",
        "files": files_info,
        "ramGb": (ram_gb * 10.0).round() / 10.0,
        "offline": offline,
        "rawOverrides": {
            "dir": ov.to_string_lossy(),
            "hasCamerasXml": ov.join("cameras.xml").is_file(),
            "hasCamconstJson": ov.join("camconst.json").is_file(),
            "hasDnglabIndex": ov.join("dnglab-cameras.json").is_file(),
            "overrideRawpyVersion": installed_rawpy_override_version(&ov),
            "customProfilesCount": custom_count,
        }
    })
}

pub async fn model_status() -> Value {
    let offline = settings::NETWORK.read().await.offline;
    tokio::task::spawn_blocking(move || model_status_sync(offline))
        .await
        .unwrap_or_else(|_| json!({ "modelReady": false, "modelSupported": false }))
}

pub fn set_custom_flux2_dir(dir: &Path) -> Result<Value, String> {
    if !dir.is_dir() {
        return Err("Selected model directory does not exist.".into());
    }
    if !flux2_weights_present(dir) {
        return Err("Required FLUX.2-klein-4B weights were not all found in the selected folder.".into());
    }
    let ptr = model_dir_pointer_file();
    if let Some(parent) = ptr.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(&ptr, dir.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    Ok(model_status_sync(false))
}

pub async fn download_flux2_model(
    app: Option<AppHandle>,
    cancel: Arc<AtomicBool>,
) -> Result<Value, String> {
    if settings::NETWORK.read().await.offline {
        return Err("Offline mode is active. Turn off Offline mode temporarily to download the AI model, or select an existing local model folder.".into());
    }
    let preflight = tokio::task::spawn_blocking(|| model_status_sync(false))
        .await
        .map_err(|e| e.to_string())?;
    if !preflight["modelSupported"].as_bool().unwrap_or(false) {
        return Err("This Mac does not meet the Apple Silicon / 16 GB RAM / 6.5 GB free disk requirements for the local AI model. Use “Cull only” instead.".into());
    }
    let dest_dir = default_photo_models_dir();
    std::fs::create_dir_all(&dest_dir)
        .map_err(|e| format!("Failed to create model folder: {e}"))?;

    let ptr = model_dir_pointer_file();
    if let Some(parent) = ptr.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let _ = std::fs::remove_file(&ptr);

    let client = reqwest::Client::builder()
        .user_agent("NutheadAIForPictures/1.0.0")
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut total_bytes_all = 0u64;
    let mut file_sizes = Vec::with_capacity(FLUX2_COMPONENTS.len());
    for (name, url, fallback_min) in FLUX2_COMPONENTS {
        let mut expected = fallback_min;
        if let Ok(head) = client.head(url).send().await {
            if let Some(len) = head.content_length() {
                expected = len;
            }
        }
        file_sizes.push((name, url, fallback_min, expected));
        total_bytes_all += expected;
    }

    let mut cumulative_done = 0u64;
    for (idx, (name, url, min_bytes, expected_bytes)) in file_sizes.iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            return Err("Download cancelled.".into());
        }
        let target = dest_dir.join(name);
        if target.is_file() {
            if let Ok(meta) = std::fs::metadata(&target) {
                if meta.len() >= *min_bytes && (*expected_bytes <= *min_bytes || meta.len() == *expected_bytes) {
                    cumulative_done += meta.len();
                    if let Some(app_h) = &app {
                        let _ = app_h.emit("photo-model-progress", json!({
                            "fileIndex": idx + 1,
                            "totalFiles": FLUX2_COMPONENTS.len(),
                            "fileName": name,
                            "downloadedBytes": cumulative_done,
                            "totalBytes": total_bytes_all,
                            "percent": ((cumulative_done as f64 / total_bytes_all.max(1) as f64) * 100.0).min(100.0),
                            "done": false,
                            "error": Value::Null,
                        }));
                    }
                    continue;
                }
            }
        }

        let part = dest_dir.join(format!("{name}.part"));
        let _ = std::fs::remove_file(&part);
        let mut resp = client
            .get(*url)
            .send()
            .await
            .map_err(|e| format!("Download step {}/{} failed: {e}", idx + 1, FLUX2_COMPONENTS.len()))?;
        if !resp.status().is_success() {
            return Err(format!("Server error at step {}/{}: HTTP {}", idx + 1, FLUX2_COMPONENTS.len(), resp.status()));
        }
        let real_len = resp.content_length().unwrap_or(*expected_bytes);
        let mut file = std::fs::File::create(&part)
            .map_err(|e| format!("Could not create file at step {}/{}: {e}", idx + 1, FLUX2_COMPONENTS.len()))?;
        let mut file_done = 0u64;
        let mut last_emit = Instant::now();

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("Transfer error at step {}/{}: {e}", idx + 1, FLUX2_COMPONENTS.len()))?
        {
            if cancel.load(Ordering::Acquire) {
                drop(file);
                let _ = std::fs::remove_file(&part);
                return Err("Download cancelled.".into());
            }
            file.write_all(&chunk)
                .map_err(|e| format!("Write error at step {}/{}: {e}", idx + 1, FLUX2_COMPONENTS.len()))?;
            file_done += chunk.len() as u64;
            if last_emit.elapsed() >= Duration::from_millis(250) {
                last_emit = Instant::now();
                let current_total = cumulative_done + file_done;
                let denom = total_bytes_all.max(current_total + (real_len.saturating_sub(file_done))).max(1);
                if let Some(app_h) = &app {
                    let _ = app_h.emit("photo-model-progress", json!({
                        "fileIndex": idx + 1,
                        "totalFiles": FLUX2_COMPONENTS.len(),
                        "fileName": name,
                        "downloadedBytes": current_total,
                        "totalBytes": denom,
                        "percent": ((current_total as f64 / denom as f64) * 100.0).clamp(0.0, 99.5),
                        "done": false,
                        "error": Value::Null,
                    }));
                }
            }
        }
        file.flush().map_err(|e| e.to_string())?;
        drop(file);
        if file_done < *min_bytes {
            let _ = std::fs::remove_file(&part);
            return Err(format!("Downloaded file {}/{} is unexpectedly small ({file_done} bytes).", idx + 1, FLUX2_COMPONENTS.len()));
        }
        std::fs::rename(&part, &target)
            .map_err(|e| format!("Failed saving file {}/{}: {e}", idx + 1, FLUX2_COMPONENTS.len()))?;
        cumulative_done += file_done;
    }

    if let Some(app_h) = &app {
        let _ = app_h.emit("photo-model-progress", json!({
            "fileIndex": FLUX2_COMPONENTS.len(),
            "totalFiles": FLUX2_COMPONENTS.len(),
            "downloadedBytes": cumulative_done,
            "totalBytes": cumulative_done,
            "percent": 100.0,
            "done": true,
            "error": Value::Null,
        }));
    }

    Ok(model_status_sync(false))
}

async fn fetch_text_with_fallbacks(client: &reqwest::Client, urls: &[&str]) -> Result<String, String> {
    let mut errs = Vec::new();
    for url in urls {
        match client.get(*url).send().await {
            Ok(resp) if resp.status().is_success() => match resp.text().await {
                Ok(text) => return Ok(text),
                Err(e) => errs.push(format!("{url}: {e}")),
            },
            Ok(resp) => errs.push(format!("{url}: HTTP {}", resp.status())),
            Err(e) => errs.push(format!("{url}: {e}")),
        }
    }
    Err(errs.join("; "))
}

pub async fn update_raw_definitions(app: Option<AppHandle>) -> Result<Value, String> {
    if settings::NETWORK.read().await.offline {
        return Err("Offline mode is active. Automatic RAW profile updates are blocked — load a local XML/JSON/TOML profile or disable Offline mode.".into());
    }
    let ov = raw_overrides_dir();
    std::fs::create_dir_all(&ov).map_err(|e| format!("Failed creating RAW overrides directory: {e}"))?;

    let client = reqwest::Client::builder()
        .user_agent("NutheadAIForPictures/1.0.0")
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut report: Vec<Value> = Vec::new();
    let mut succeeded = 0usize;

    let emit_step = |step: &str, msg: &str| {
        if let Some(h) = &app {
            let _ = h.emit("photo-raw-update-progress", json!({ "source": step, "message": msg }));
        }
    };

    emit_step("rawspeed", "Fetching RawSpeed cameras.xml…");
    match fetch_text_with_fallbacks(
        &client,
        &[
            "https://raw.githubusercontent.com/darktable-org/rawspeed/develop/data/cameras.xml",
            "https://cdn.jsdelivr.net/gh/darktable-org/rawspeed@develop/data/cameras.xml",
        ],
    )
    .await
    {
        Ok(xml) if xml.contains("<Cameras") && xml.contains("</Cameras>") => {
            let tmp = ov.join("cameras.xml.tmp");
            if std::fs::write(&tmp, xml.as_bytes()).is_ok() && std::fs::rename(&tmp, ov.join("cameras.xml")).is_ok() {
                succeeded += 1;
                report.push(json!({"name": "Darktable RawSpeed (cameras.xml)", "ok": true, "detail": format!("{} KB updated", xml.len() / 1024)}));
            } else {
                report.push(json!({"name": "Darktable RawSpeed (cameras.xml)", "ok": false, "detail": "Save failed"}));
            }
        }
        Ok(_) => report.push(json!({"name": "Darktable RawSpeed (cameras.xml)", "ok": false, "detail": "Invalid XML"})),
        Err(e) => report.push(json!({"name": "Darktable RawSpeed (cameras.xml)", "ok": false, "detail": e})),
    }

    emit_step("rawtherapee", "Fetching RawTherapee camconst.json…");
    match fetch_text_with_fallbacks(
        &client,
        &[
            "https://raw.githubusercontent.com/RawTherapee/RawTherapee/dev/rtengine/camconst.json",
            "https://cdn.jsdelivr.net/gh/RawTherapee/RawTherapee@dev/rtengine/camconst.json",
        ],
    )
    .await
    {
        Ok(text) if text.contains("camera_constants") => {
            let tmp = ov.join("camconst.json.tmp");
            if std::fs::write(&tmp, text.as_bytes()).is_ok() && std::fs::rename(&tmp, ov.join("camconst.json")).is_ok() {
                succeeded += 1;
                report.push(json!({"name": "RawTherapee (camconst.json)", "ok": true, "detail": format!("{} KB updated", text.len() / 1024)}));
            } else {
                report.push(json!({"name": "RawTherapee (camconst.json)", "ok": false, "detail": "Save failed"}));
            }
        }
        Ok(_) => report.push(json!({"name": "RawTherapee (camconst.json)", "ok": false, "detail": "Unexpected format"})),
        Err(e) => report.push(json!({"name": "RawTherapee (camconst.json)", "ok": false, "detail": e})),
    }

    emit_step("dnglab", "Checking DNGLab / Rawler camera index…");
    match client
        .get("https://api.github.com/repos/dnglab/dnglab/contents/rawler/data/cameras")
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(val) if val.is_array() => {
                let count = val.as_array().map(|a| a.len()).unwrap_or(0);
                let _ = std::fs::write(ov.join("dnglab-cameras.json"), serde_json::to_vec_pretty(&val).unwrap_or_default());
                succeeded += 1;
                report.push(json!({"name": "DNGLab / Rawler camera index", "ok": true, "detail": format!("{count} vendor folders checked")}));
            }
            Ok(_) => report.push(json!({"name": "DNGLab / Rawler camera index", "ok": false, "detail": "Unexpected response"})),
            Err(e) => report.push(json!({"name": "DNGLab / Rawler camera index", "ok": false, "detail": e.to_string()})),
        },
        Ok(resp) => report.push(json!({"name": "DNGLab / Rawler camera index", "ok": false, "detail": format!("HTTP {}", resp.status())})),
        Err(e) => report.push(json!({"name": "DNGLab / Rawler camera index", "ok": false, "detail": e.to_string()})),
    }

    Ok(json!({
        "succeededCount": succeeded,
        "totalSources": report.len(),
        "allFailed": succeeded == 0,
        "sources": report,
    }))
}

pub fn import_custom_raw_profile(path: &Path) -> Result<Value, String> {
    if !path.is_file() {
        return Err("Selected profile file was not found.".into());
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !["xml", "json", "toml"].contains(&ext.as_str()) {
        return Err("Please choose an XML, JSON, or TOML profile file.".into());
    }
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() == 0 || meta.len() > 25 * 1024 * 1024 {
        return Err("Profile file is empty or exceeds 25 MB.".into());
    }
    let content = std::fs::read_to_string(path).map_err(|e| format!("File is not valid UTF-8: {e}"))?;
    match ext.as_str() {
        "json" => {
            serde_json::from_str::<Value>(&content).map_err(|e| format!("Invalid JSON profile: {e}"))?;
        }
        "toml" => {
            content.parse::<toml_edit::DocumentMut>().map_err(|e| format!("Invalid TOML profile: {e}"))?;
        }
        "xml" => {
            if !content.contains('<') || !content.contains('>') {
                return Err("Invalid XML profile.".into());
            }
            if let Some(py) = find_bundled_python() {
                let res = Command::new(py)
                    .args(["-c", "import sys, xml.etree.ElementTree as ET; ET.parse(sys.argv[1])"])
                    .arg(path)
                    .env("PYTHONDONTWRITEBYTECODE", "1")
                    .output()
                    .map_err(|e| e.to_string())?;
                if !res.status.success() {
                    return Err(format!("XML syntax error: {}", String::from_utf8_lossy(&res.stderr).trim()));
                }
            }
        }
        _ => {}
    }

    let raw_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("custom-profile.xml");
    let safe_name: String = raw_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
        .collect();
    let dest_dir = raw_overrides_dir().join("custom");
    std::fs::create_dir_all(&dest_dir).map_err(|e| e.to_string())?;
    let dest = dest_dir.join(safe_name);
    std::fs::write(&dest, content.as_bytes()).map_err(|e| e.to_string())?;

    Ok(json!({
        "imported": true,
        "path": dest.to_string_lossy(),
        "fileName": dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
    }))
}

pub fn scan(app: Option<&AppHandle>, sources: &[BrollSourceEntry], source_mode: &str) -> Result<Value, String> {
    if sources.is_empty() {
        return Err("Please select input folders or files first.".into());
    }
    let rt = photo_runtime()?;
    let ov = raw_overrides_dir();
    let mut cmd = Command::new(&rt.python);
    cmd.arg(&rt.adapter)
        .arg("--scan")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("NUTHEAD_RAW_OVERRIDES_DIR", &ov);
    if let Some(lib) = &rt.extra_lib_dir {
        cmd.env("NUTHEAD_ALGORITHMS_LIB", lib);
    }
    if let Some(mdir) = &rt.extra_models_dir {
        cmd.env("NUTHEAD_ALGORITHMS_MODELS", mdir);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to start photo scan: {e}"))?;

    let req = json!({
        "sources": sources,
        "sourceMode": source_mode,
        "overridesDir": ov,
        "rawDecodeBin": rt.raw_decode,
    });
    if let Some(mut stdin) = child.stdin.take() {
        serde_json::to_writer(&mut stdin, &req).map_err(|e| e.to_string())?;
    }
    let stdout = child.stdout.take().ok_or("No output from photo scan.")?;
    let mut summary = Value::Null;
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        if let Ok(msg) = serde_json::from_str::<Value>(&line) {
            match msg["type"].as_str() {
                Some("scan") => {
                    if let Some(h) = app {
                        let _ = h.emit("photo-scan", &msg);
                    }
                }
                Some("summary") => summary = msg,
                Some("error") => {
                    return Err(msg["error"].as_str().unwrap_or("Photo scan failed.").to_string());
                }
                _ => {}
            }
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() || summary.is_null() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Photo scan failed: {}", stderr.trim()));
    }
    Ok(summary)
}

const RAW_EXTS: &[&str] = &[
    "arw", "cr2", "cr3", "nef", "nrw", "dng", "raf", "rw2", "orf", "pef", "srw", "x3f",
    "iiq", "3fr", "fff", "erf", "mrw", "dcr", "kdc", "mef", "mos", "rwl", "srf", "sr2", "raw",
];
const RASTER_EXTS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "heic", "heif", "webp"];
const SKIP_DIRS: &[&str] = &["_output", "_qa", "_nuthead_photo", "_metadata", ".nuthead-work", "tiff", ".git", "node_modules"];

fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let t: Vec<char> = text.to_lowercase().chars().collect();
    let (mut pi, mut ti, mut star_pi, mut star_ti) = (0usize, 0usize, None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn matches_name_filters(name: &str, include: &[String], exclude: &[String]) -> bool {
    if exclude.iter().any(|pat| !pat.trim().is_empty() && glob_match_ci(pat.trim(), name)) {
        return false;
    }
    let active_inc: Vec<&str> = include.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if active_inc.is_empty() {
        return true;
    }
    active_inc.iter().any(|pat| glob_match_ci(pat, name))
}

fn collect_photo_candidates(dir: &Path, recursive: bool, depth: usize, exclude_dir: Option<&Path>, out: &mut Vec<PathBuf>) {
    if depth > 12 || out.len() >= 10_000 {
        return;
    }
    let canon_dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    if exclude_dir.is_some_and(|ex| canon_dir == ex || canon_dir.starts_with(ex)) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if recursive && !SKIP_DIRS.iter().any(|s| s.eq_ignore_ascii_case(&name)) {
                collect_photo_candidates(&path, true, depth + 1, exclude_dir, out);
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
}

pub fn estimate_photo_unscaled(cfg: &PhotoConfig) -> (f64, usize, usize, usize) {
    let exclude_out = if cfg.output_path.trim().is_empty() {
        None
    } else {
        let op = Path::new(cfg.output_path.trim());
        Some(op.canonicalize().unwrap_or_else(|_| op.to_path_buf()))
    };
    let mut raw_paths: Vec<PathBuf> = Vec::new();
    for src in &cfg.sources {
        let p = PathBuf::from(&src.path);
        if p.is_file() {
            raw_paths.push(p);
        } else if p.is_dir() {
            collect_photo_candidates(&p, src.recursive, 0, exclude_out.as_deref(), &mut raw_paths);
        }
    }

    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut by_stem: BTreeMap<(PathBuf, String), Vec<(PathBuf, bool)>> = BTreeMap::new();
    for p in raw_paths {
        if !seen.insert(p.clone()) {
            continue;
        }
        let Some(ext) = p.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()) else {
            continue;
        };
        let is_raw = RAW_EXTS.contains(&ext.as_str());
        let is_raster = RASTER_EXTS.contains(&ext.as_str());
        if !is_raw && !is_raster {
            continue;
        }
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !matches_name_filters(fname, &cfg.filters.include_names, &cfg.filters.exclude_names) {
            continue;
        }
        let parent = p.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        by_stem.entry((parent, stem)).or_default().push((p, is_raw));
    }

    let mode = if cfg.filters.source_mode.trim().is_empty() {
        "raw_prefer"
    } else {
        cfg.filters.source_mode.as_str()
    };
    let mut total_files = 0usize;
    let mut raw_count = 0usize;
    for (_, group) in by_stem {
        let has_raw = group.iter().any(|(_, r)| *r);
        for (_, is_raw) in group {
            if mode == "raw_only" && !is_raw {
                continue;
            }
            if mode == "jpeg_only" && is_raw {
                continue;
            }
            if (mode == "all" || mode == "raw_prefer") && has_raw && !is_raw {
                continue;
            }
            total_files += 1;
            if is_raw {
                raw_count += 1;
            }
        }
    }

    if total_files == 0 {
        return (0.0, 0, 0, 0);
    }
    let other = total_files - raw_count;
    let overhead = 3.0 + if cfg.engine == "flux2_local" { 5.0 } else { 0.0 };
    let scan_cost = if cfg.culling.enabled {
        raw_count as f64 * 0.55 + other as f64 * 0.20
    } else {
        raw_count as f64 * 0.15 + other as f64 * 0.06
    };
    let surviving_est = if cfg.culling.enabled && total_files > 2 {
        ((total_files as f64) * 0.78).round().max(1.0) as usize
    } else {
        total_files
    };
    let raw_frac = raw_count as f64 / total_files as f64;
    let per_photo = match cfg.engine.as_str() {
        "flux2_local" => {
            (if system_ram_gb() <= 24.5 { 145.0 } else { 115.0 })
                + raw_frac * 2.0
                + if cfg.export_tiff { 2.0 } else { 0.0 }
        }
        _ => 0.05,
    };
    let unscaled_secs = (overhead + scan_cost + surviving_est as f64 * per_photo).max(5.0);
    (unscaled_secs, total_files, raw_count, surviving_est)
}

pub fn estimate_photo(cfg: &PhotoConfig) -> Value {
    let (unscaled, total, raw_count, surviving) = estimate_photo_unscaled(cfg);
    let factor = photo_speed(&cfg.engine);
    let est = if total == 0 {
        0.0
    } else {
        (unscaled * factor).max(5.0)
    };
    json!({
        "estimatedSeconds": est.round(),
        "unscaledSeconds": unscaled.round(),
        "fileCount": total,
        "rawCount": raw_count,
        "survivingEstimate": surviving,
        "engine": cfg.engine,
        "perfMode": if cfg.perf_mode.eq_ignore_ascii_case("fast") { "fast" } else { "normal" },
        "ramGb": (system_ram_gb() * 10.0).round() / 10.0,
        "learnedFactor": (factor * 1000.0).round() / 1000.0,
    })
}

fn spawn_and_stream(
    flag: &str,
    payload: &Value,
    cancel: &Arc<AtomicBool>,
    progress: &JobProgressFn,
    default_msg: &str,
    initial_est_secs: f64,
    en: bool,
) -> Result<Value, String> {
    let rt = photo_runtime()?;
    let ov = raw_overrides_dir();
    let mut cmd = Command::new(&rt.python);
    cmd.arg(&rt.adapter)
        .arg(flag)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("NUTHEAD_RAW_OVERRIDES_DIR", &ov);
    if let Some(lib) = &rt.extra_lib_dir {
        cmd.env("NUTHEAD_ALGORITHMS_LIB", lib);
    }
    if let Some(mdir) = &rt.extra_models_dir {
        cmd.env("NUTHEAD_ALGORITHMS_MODELS", mdir);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            if en {
                format!("Could not start photo processing: {e}")
            } else {
                format!("Bildbearbeitung konnte nicht starten: {e}")
            }
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        serde_json::to_writer(&mut stdin, payload).map_err(|e| e.to_string())?;
    }
    let pid = child.id();
    let finished = Arc::new(AtomicBool::new(false));
    let cancel_watch = {
        let cancel = Arc::clone(cancel);
        let finished = Arc::clone(&finished);
        std::thread::spawn(move || {
            let mut killed_term = false;
            let mut term_at: Option<Instant> = None;
            while !finished.load(Ordering::Acquire) {
                if cancel.load(Ordering::Acquire) {
                    if !killed_term {
                        let _ = Command::new("/usr/bin/pkill").args(["-TERM", "-P", &pid.to_string()]).output();
                        let _ = Command::new("/bin/kill").args(["-TERM", &pid.to_string()]).output();
                        killed_term = true;
                        term_at = Some(Instant::now());
                    } else if term_at.map(|t| t.elapsed() >= Duration::from_millis(1500)).unwrap_or(false) {
                        let _ = Command::new("/usr/bin/pkill").args(["-KILL", "-P", &pid.to_string()]).output();
                        let _ = Command::new("/bin/kill").args(["-KILL", &pid.to_string()]).output();
                        break;
                    }
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        })
    };

    let stdout = child.stdout.take().ok_or_else(|| {
        if en { "No output from photo processing." } else { "Keine Ausgabe von Bildbearbeitung." }
    })?;
    let mut final_msg = Value::Null;
    let mut error_msg: Option<String> = None;
    let started = Instant::now();
    let base_est = initial_est_secs.max(5.0);

    for line in BufReader::new(stdout).lines() {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let line = line.map_err(|e| e.to_string())?;
        if let Ok(msg) = serde_json::from_str::<Value>(&line) {
            match msg["type"].as_str() {
                Some("progress") => {
                    let p = msg["progress"].as_f64().unwrap_or(0.1).clamp(0.02, 0.99);
                    let st = msg["stage"].as_str().unwrap_or("photo_grade").to_string();
                    let m = msg["message"].as_str().unwrap_or(default_msg).to_string();
                    let elapsed = started.elapsed().as_secs_f64();
                    let rem = if let (Some(idx_u), Some(tot_u)) = (msg["itemIndex"].as_u64(), msg["itemTotal"].as_u64()) {
                        let total_f = tot_u.max(1) as f64;
                        let done_items = (idx_u.saturating_sub(1) as f64)
                            + msg["itemSubFrac"].as_f64().unwrap_or(0.0).clamp(0.0, 0.99);
                        let rem_items = (total_f - done_items).max(0.0);
                        let prior_per_item = base_est / total_f;
                        let sec_per_item = if let Some(avg_s) =
                            msg["avgItemSec"].as_f64().filter(|v| v.is_finite() && *v > 0.05)
                        {
                            let w = (idx_u.saturating_sub(1) as f64 / 3.0).clamp(0.0, 1.0);
                            prior_per_item * (1.0 - w) + avg_s * w
                        } else {
                            prior_per_item
                        };
                        (rem_items * sec_per_item).max(1.0)
                    } else if st == "photo_cull" || st == "photo_scan" {
                        (base_est - elapsed).max(5.0)
                    } else {
                        let pace_rem = if p >= 0.08 { elapsed * (1.0 - p) / p } else { base_est * (1.0 - p) };
                        let w = ((p - 0.08) / 0.35).clamp(0.0, 1.0);
                        ((1.0 - w) * base_est * (1.0 - p) + w * pace_rem).max(1.0)
                    };
                    progress(ProgressEvent {
                        progress: p,
                        stage: st,
                        message: m,
                        done: false,
                        error: None,
                        saved_file_path: None,
                        estimated_remaining_secs: Some(rem),
                    });
                }
                Some("done") => final_msg = msg,
                Some("error") => {
                    error_msg = Some(
                        msg["error"]
                            .as_str()
                            .unwrap_or(if en { "Unknown error" } else { "Unbekannter Fehler" })
                            .to_string(),
                    );
                }
                _ => {}
            }
        }
    }

    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    finished.store(true, Ordering::Release);
    let _ = cancel_watch.join();
    if cancel.load(Ordering::Acquire) {
        return Err(if en { "Cancelled." } else { "Abgebrochen." }.into());
    }
    if let Some(err) = error_msg {
        return Err(err);
    }
    if !out.status.success() || final_msg.is_null() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: String = stderr.chars().rev().take(600).collect::<String>().chars().rev().collect();
        return Err(if en {
            format!("Photo processing failed: {tail}")
        } else {
            format!("Bildbearbeitung fehlgeschlagen: {tail}")
        });
    }
    Ok(final_msg)
}

pub async fn run_job(
    cfg: PhotoConfig,
    cancel: Arc<AtomicBool>,
    progress: JobProgressFn,
) -> Result<(String, u64), String> {
    let en = cfg.ui_language == "en";
    if cfg.sources.is_empty() {
        return Err(if en {
            "Please select input folders or files."
        } else {
            "Bitte Eingabeordner oder Dateien auswählen."
        }
        .into());
    }
    if cfg.output_path.trim().is_empty() {
        return Err(if en {
            "Please select an output folder."
        } else {
            "Bitte einen Ausgabeordner auswählen."
        }
        .into());
    }
    let rt = photo_runtime()?;
    let model_dir = active_photo_models_dir();
    let ov = raw_overrides_dir();

    let payload = json!({
        "sources": cfg.sources,
        "outputPath": cfg.output_path,
        "engine": cfg.engine,
        "perfMode": if cfg.perf_mode.eq_ignore_ascii_case("fast") { "fast" } else { "normal" },
        "filters": cfg.filters,
        "culling": cfg.culling,
        "prompt": cfg.prompt,
        "strength": cfg.strength,
        "allowCrop": cfg.allow_crop,
        "exportTiff": cfg.export_tiff,
        "naming": cfg.naming,
        "modelDir": model_dir,
        "sdCliBin": rt.sd_cli,
        "rawDecodeBin": rt.raw_decode,
        "visionMasksBin": rt.vision_masks,
        "denoiseBin": rt.denoise_bin,
        "denoiseModel": rt.denoise_model,
        "overridesDir": ov,
        "uiLanguage": cfg.ui_language,
    });

    let (unscaled_pred, _, _, _) = estimate_photo_unscaled(&cfg);
    let initial_est = (unscaled_pred * photo_speed(&cfg.engine)).max(5.0);
    let run_start = Instant::now();

    let result = tokio::task::spawn_blocking({
        let cancel = Arc::clone(&cancel);
        let progress_cb = Arc::clone(&progress);
        move || {
            spawn_and_stream(
                "--run",
                &payload,
                &cancel,
                &progress_cb,
                if en { "Processing photos…" } else { "Verarbeite Bilder…" },
                initial_est,
                en,
            )
        }
    })
    .await
    .map_err(|e| e.to_string())??;

    learn_photo_speed(&cfg.engine, run_start.elapsed().as_secs_f64(), unscaled_pred);

    let exported = result["exportedCount"].as_u64().unwrap_or(0);
    let out_dir = result["outputDir"]
        .as_str()
        .unwrap_or(&cfg.output_path)
        .to_string();
    Ok((out_dir, exported))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{PhotoCullingConfig, PhotoFilters, PhotoNamingConfig};

    #[tokio::test]
    async fn offline_blocks_flux2_download_and_raw_update() {
        let _g = settings::test_lock();
        let dir = std::env::temp_dir().join(format!("nuthead_pic_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("NUTHEAD_PICTURES_TEST_DATA", &dir);

        settings::NETWORK.write().await.offline = true;
        let cancel = Arc::new(AtomicBool::new(false));
        let dl = download_flux2_model(None, cancel).await;
        assert!(dl.is_err());
        assert!(dl.unwrap_err().to_lowercase().contains("offline"));

        let up = update_raw_definitions(None).await;
        assert!(up.is_err());
        assert!(up.unwrap_err().to_lowercase().contains("offline"));

        settings::NETWORK.write().await.offline = false;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn estimate_photo_counts_raw_prefer_correctly() {
        let dir = std::env::temp_dir().join(format!("nuthead_pic_est_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("DSC0001.ARW"), b"raw").unwrap();
        std::fs::write(dir.join("DSC0001.JPG"), b"jpg").unwrap();
        std::fs::write(dir.join("DSC0002.JPG"), b"jpg").unwrap();

        let cfg = PhotoConfig {
            sources: vec![BrollSourceEntry {
                id: "1".into(),
                path: dir.to_string_lossy().into_owned(),
                name: "Test".into(),
                kind: "folder".into(),
                recursive: false,
            }],
            output_path: dir.join("Export").to_string_lossy().into_owned(),
            project_name: "Test".into(),
            filters: PhotoFilters::default(),
            culling: PhotoCullingConfig::default(),
            engine: "flux2_local".into(),
            prompt: String::new(),
            strength: 0.8,
            allow_crop: true,
            export_tiff: false,
            naming: PhotoNamingConfig::default(),
            ui_language: "en".into(),
        };

        let est = estimate_photo(&cfg);
        assert_eq!(est["fileCount"].as_u64(), Some(2));
        assert_eq!(est["rawCount"].as_u64(), Some(1));
        assert!(est["estimatedSeconds"].as_f64().unwrap_or(0.0) > 10.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_raw_profile_validates_json_and_extension() {
        let dir = std::env::temp_dir().join(format!("nuthead_pic_prof_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("NUTHEAD_PICTURES_TEST_DATA", &dir);

        let bad_ext = dir.join("bad.txt");
        std::fs::write(&bad_ext, "hello").unwrap();
        assert!(import_custom_raw_profile(&bad_ext).is_err());

        let bad_json = dir.join("broken.json");
        std::fs::write(&bad_json, "{ not json").unwrap();
        assert!(import_custom_raw_profile(&bad_json).is_err());

        let good_json = dir.join("camera.json");
        std::fs::write(&good_json, r#"{"make_model": "SONY ILCE-9M3"}"#).unwrap();
        let res = import_custom_raw_profile(&good_json);
        assert!(res.is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
