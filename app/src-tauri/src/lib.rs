mod models;
mod photo;
mod settings;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};
use uuid::Uuid;

use crate::models::{BrollSourceEntry, PhotoConfig, ProgressEvent, ProjectJobSummary};

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Default)]
struct AppState {
    jobs: Mutex<Vec<ProjectJobSummary>>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    model_dl_cancel: Mutex<Option<Arc<AtomicBool>>>,
}

const PHOTO_EXTS: &[&str] = &[
    "arw", "cr2", "cr3", "nef", "nrw", "dng", "raf", "orf", "rw2", "pef", "srw", "sr2", "srf",
    "iiq", "3fr", "fff", "rwl", "x3f", "erf", "kdc", "dcr", "mrw", "mos", "raw", "jpg", "jpeg",
    "png", "tif", "tiff", "heic", "heif", "webp",
];

fn inspect_photo_paths(paths: Vec<String>) -> Vec<BrollSourceEntry> {
    let mut out = Vec::new();
    for p_str in paths {
        let p = Path::new(&p_str);
        if !p.exists() {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&p_str)
            .to_string();
        if p.is_dir() {
            out.push(BrollSourceEntry {
                id: Uuid::new_v4().to_string(),
                path: p_str,
                name,
                kind: "folder".to_string(),
                recursive: true,
            });
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| PHOTO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        {
            out.push(BrollSourceEntry {
                id: Uuid::new_v4().to_string(),
                path: p_str,
                name,
                kind: "file".to_string(),
                recursive: false,
            });
        }
    }
    out
}

#[cfg(target_os = "macos")]
async fn open_mixed_panel(app: &AppHandle, panel_title: String) -> Vec<String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let scheduled = app.run_on_main_thread(move || {
        use objc2::MainThreadMarker;
        use objc2_app_kit::{NSModalResponseOK, NSOpenPanel};
        use objc2_foundation::NSString;

        let Some(mtm) = MainThreadMarker::new() else {
            let _ = tx.send(Vec::new());
            return;
        };
        let panel = NSOpenPanel::openPanel(mtm);
        panel.setCanChooseFiles(true);
        panel.setCanChooseDirectories(true);
        panel.setAllowsMultipleSelection(true);
        panel.setResolvesAliases(true);
        let ns_title = NSString::from_str(&panel_title);
        panel.setTitle(Some(&ns_title));
        let mut paths = Vec::new();
        if panel.runModal() == NSModalResponseOK {
            for url in panel.URLs() {
                if let Some(p) = url.path() {
                    paths.push(p.to_string());
                }
            }
        }
        let _ = tx.send(paths);
    });
    if scheduled.is_err() {
        return Vec::new();
    }
    rx.await.unwrap_or_default()
}

#[tauri::command]
async fn pick_photo_sources(app: AppHandle, title: Option<String>) -> Vec<BrollSourceEntry> {
    #[cfg(target_os = "macos")]
    {
        let panel_title = title.unwrap_or_else(|| "Select photo folders or image/RAW files".to_string());
        let paths = open_mixed_panel(&app, panel_title).await;
        return tokio::task::spawn_blocking(move || inspect_photo_paths(paths))
            .await
            .unwrap_or_default();
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (app, title);
        Vec::new()
    }
}

#[tauri::command]
async fn inspect_photo_sources_cmd(paths: Vec<String>) -> Vec<BrollSourceEntry> {
    tokio::task::spawn_blocking(move || inspect_photo_paths(paths))
        .await
        .unwrap_or_default()
}

#[tauri::command]
async fn pick_folder(
    app: AppHandle,
    title: Option<String>,
    default_dir: Option<String>,
) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let panel_title = title.unwrap_or_else(|| "Choose folder".to_string());
        let scheduled = app.run_on_main_thread(move || {
            use objc2::MainThreadMarker;
            use objc2_app_kit::{NSModalResponseOK, NSOpenPanel};
            use objc2_foundation::{NSString, NSURL};

            let Some(mtm) = MainThreadMarker::new() else {
                let _ = tx.send(None);
                return;
            };
            let panel = NSOpenPanel::openPanel(mtm);
            panel.setCanChooseFiles(false);
            panel.setCanChooseDirectories(true);
            panel.setCanCreateDirectories(true);
            panel.setAllowsMultipleSelection(false);
            panel.setResolvesAliases(true);
            let ns_title = NSString::from_str(&panel_title);
            panel.setTitle(Some(&ns_title));
            if let Some(dir) = default_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let p = Path::new(dir);
                let target = if p.is_dir() { Some(p) } else { p.parent().filter(|pp| pp.is_dir()) };
                if let Some(t) = target {
                    let ns_dir = NSString::from_str(&t.to_string_lossy());
                    let url = NSURL::fileURLWithPath(&ns_dir);
                    panel.setDirectoryURL(Some(&url));
                }
            }
            let picked = if panel.runModal() == NSModalResponseOK {
                panel.URL().and_then(|u| u.path()).map(|p| p.to_string())
            } else {
                None
            };
            let _ = tx.send(picked);
        });
        if scheduled.is_err() {
            return None;
        }
        return rx.await.ok().flatten();
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (app, title, default_dir);
        None
    }
}

#[tauri::command]
async fn pick_raw_profile_file(app: AppHandle, title: Option<String>) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    let (tx, rx) = tokio::sync::oneshot::channel();
    app.dialog()
        .file()
        .set_title(title.unwrap_or_else(|| "Select camera profile (XML / JSON / TOML)".to_string()))
        .add_filter("Camera Profile", &["xml", "json", "toml"])
        .pick_file(move |file| {
            let p = file.and_then(|f| f.as_path().map(|p| p.to_string_lossy().to_string()));
            let _ = tx.send(p);
        });
    rx.await.ok().flatten()
}

#[tauri::command]
async fn photo_scan(
    app: AppHandle,
    sources: Vec<BrollSourceEntry>,
    source_mode: Option<String>,
) -> Result<Value, String> {
    let mode = source_mode.unwrap_or_else(|| "raw_prefer".to_string());
    tokio::task::spawn_blocking(move || photo::scan(Some(&app), &sources, &mode))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn estimate_photo(config: PhotoConfig) -> Value {
    tokio::task::spawn_blocking(move || photo::estimate_photo(&config))
        .await
        .unwrap_or_else(|_| json!({"estimatedSeconds": 0, "fileCount": 0, "rawCount": 0}))
}

#[tauri::command]
async fn photo_model_status() -> Value {
    photo::model_status().await
}

#[tauri::command]
async fn photo_download_model(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut g = state.model_dl_cancel.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = g.take() {
            prev.store(true, Ordering::Release);
        }
        *g = Some(Arc::clone(&cancel));
    }
    let res = photo::download_flux2_model(Some(app), Arc::clone(&cancel)).await;
    let mut g = state.model_dl_cancel.lock().unwrap_or_else(|e| e.into_inner());
    *g = None;
    res
}

#[tauri::command]
async fn photo_cancel_model_download(state: State<'_, AppState>) -> Result<(), String> {
    if let Some(c) = state.model_dl_cancel.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        c.store(true, Ordering::Release);
    }
    Ok(())
}

#[tauri::command]
async fn photo_set_model_dir(dir: String) -> Result<Value, String> {
    let p = PathBuf::from(dir.trim());
    tokio::task::spawn_blocking(move || photo::set_custom_flux2_dir(&p))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn photo_update_raw_support(app: AppHandle) -> Result<Value, String> {
    photo::update_raw_definitions(Some(app)).await
}

#[tauri::command]
async fn photo_import_raw_profile(path: String) -> Result<Value, String> {
    let p = PathBuf::from(path.trim());
    tokio::task::spawn_blocking(move || photo::import_custom_raw_profile(&p))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn photo_start(
    app: AppHandle,
    state: State<'_, AppState>,
    config: PhotoConfig,
) -> Result<ProjectJobSummary, String> {
    let en = config.ui_language == "en";
    if config.sources.is_empty() {
        return Err(if en {
            "Please select at least one input folder or file."
        } else {
            "Bitte mindestens einen Eingabeordner oder eine Datei wählen."
        }
        .into());
    }
    if config.output_path.trim().is_empty() {
        return Err(if en {
            "Please choose an output folder."
        } else {
            "Bitte einen Ausgabeordner wählen."
        }
        .into());
    }

    let est = tokio::task::spawn_blocking({
        let c = config.clone();
        move || photo::estimate_photo(&c)
    })
    .await
    .unwrap_or_else(|_| json!({"estimatedSeconds": 30}));
    let est_secs = est["estimatedSeconds"].as_f64().unwrap_or(30.0);

    let job_id = Uuid::new_v4().to_string();
    let title = if config.project_name.trim().is_empty() {
        "Photo Processing".to_string()
    } else {
        config.project_name.trim().to_string()
    };
    let initial = ProjectJobSummary {
        job_id: job_id.clone(),
        title,
        engine: config.engine.clone(),
        status: "running".to_string(),
        progress: 0.02,
        stage: "photo_start".to_string(),
        message: if en { "Starting photo pipeline…" } else { "Starte Bildpipeline…" }.to_string(),
        created_at_ms: now_ms(),
        finished_at_ms: None,
        estimated_total_secs: est_secs,
        estimated_remaining_secs: Some(est_secs),
        saved_file_path: Some(config.output_path.clone()),
        output_folder_path: Some(config.output_path.clone()),
        error: None,
    };

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut jobs = state.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.insert(0, initial.clone());
    }
    {
        let mut cancels = state.cancels.lock().unwrap_or_else(|e| e.into_inner());
        cancels.insert(job_id.clone(), Arc::clone(&cancel));
    }

    let app_handle = app.clone();
    let jid = job_id.clone();
    let out_fallback = config.output_path.clone();
    tokio::spawn(async move {
        let app_ev = app_handle.clone();
        let jid_ev = jid.clone();
        let cb: photo::JobProgressFn = Arc::new(move |ev: ProgressEvent| {
            let st: State<'_, AppState> = app_ev.state();
            {
                let mut jobs = st.jobs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(j) = jobs.iter_mut().find(|x| x.job_id == jid_ev) {
                    j.progress = ev.progress;
                    j.stage = ev.stage.clone();
                    j.message = ev.message.clone();
                    j.estimated_remaining_secs = ev.estimated_remaining_secs;
                }
            }
            let _ = app_ev.emit("job-progress", json!({ "jobId": jid_ev, "event": ev }));
        });

        let outcome = photo::run_job(config, Arc::clone(&cancel), cb).await;
        let st: State<'_, AppState> = app_handle.state();
        {
            let mut cancels = st.cancels.lock().unwrap_or_else(|e| e.into_inner());
            cancels.remove(&jid);
        }
        let final_ev = match outcome {
            Ok((out_dir, exported)) => {
                let msg = if en {
                    format!("Completed — {exported} photos exported.")
                } else {
                    format!("Fertig — {exported} Bilder exportiert.")
                };
                let mut jobs = st.jobs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(j) = jobs.iter_mut().find(|x| x.job_id == jid) {
                    j.status = "done".into();
                    j.progress = 1.0;
                    j.stage = "done".into();
                    j.message = msg.clone();
                    j.finished_at_ms = Some(now_ms());
                    j.estimated_remaining_secs = Some(0.0);
                    j.saved_file_path = Some(out_dir.clone());
                    j.output_folder_path = Some(out_dir.clone());
                }
                ProgressEvent {
                    progress: 1.0,
                    stage: "done".into(),
                    message: msg,
                    done: true,
                    error: None,
                    saved_file_path: Some(out_dir),
                    estimated_remaining_secs: Some(0.0),
                }
            }
            Err(err) => {
                let was_cancel = cancel.load(Ordering::Acquire);
                let mut jobs = st.jobs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(j) = jobs.iter_mut().find(|x| x.job_id == jid) {
                    j.status = if was_cancel { "cancelled" } else { "error" }.into();
                    j.stage = j.status.clone();
                    j.message = err.clone();
                    j.finished_at_ms = Some(now_ms());
                    j.estimated_remaining_secs = Some(0.0);
                    j.error = (!was_cancel).then(|| err.clone());
                    j.output_folder_path = Some(out_fallback);
                }
                ProgressEvent {
                    progress: 0.0,
                    stage: if was_cancel { "cancelled" } else { "error" }.into(),
                    message: err.clone(),
                    done: true,
                    error: (!was_cancel).then_some(err),
                    saved_file_path: None,
                    estimated_remaining_secs: Some(0.0),
                }
            }
        };
        let _ = app_handle.emit("job-progress", json!({ "jobId": jid, "event": final_ev }));
    });

    Ok(initial)
}

#[tauri::command]
fn get_jobs(state: State<'_, AppState>) -> Vec<ProjectJobSummary> {
    state.jobs.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[tauri::command]
fn cancel_job(state: State<'_, AppState>, job_id: String) -> bool {
    if let Some(c) = state.cancels.lock().unwrap_or_else(|e| e.into_inner()).get(&job_id) {
        c.store(true, Ordering::Release);
        return true;
    }
    false
}

#[tauri::command]
async fn get_settings() -> settings::Settings {
    settings::NETWORK.read().await.clone()
}

#[tauri::command]
async fn set_offline(offline: bool) -> Result<settings::Settings, String> {
    let mut s = settings::NETWORK.write().await;
    s.offline = offline;
    settings::save(&s)?;
    Ok(s.clone())
}

#[tauri::command]
async fn set_language(language: String) -> Result<settings::Settings, String> {
    let mut s = settings::NETWORK.write().await;
    s.language = Some(language);
    settings::save(&s)?;
    Ok(s.clone())
}

#[tauri::command]
async fn open_path(path: String) -> Result<(), String> {
    let p = PathBuf::from(path);
    if !p.exists() {
        return Err("Path does not exist.".into());
    }
    Command::new("/usr/bin/open")
        .arg(&p)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
async fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err("Only http/https URLs are allowed.".into());
    }
    Command::new("/usr/bin/open")
        .arg(trimmed)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn get_legal_info() -> Value {
    let read_doc = |name: &str| -> String {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(res) = exe.parent().and_then(|p| p.parent()).map(|c| c.join("Resources")) {
                let p = res.join(name);
                if let Ok(s) = std::fs::read_to_string(p) {
                    return s;
                }
            }
        }
        let dev = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(name);
        std::fs::read_to_string(dev).unwrap_or_default()
    };
    json!({
        "license": read_doc("LICENSE"),
        "notice": read_doc("NOTICE"),
        "thirdParty": read_doc("THIRD_PARTY_NOTICES.md"),
    })
}


#[tauri::command]
fn set_photo_perf_mode(mode: String, output_dir: Option<String>) -> Result<String, String> {
    photo::set_photo_perf_mode(&mode, output_dir.as_deref())
}

#[tauri::command]
fn get_photo_perf_mode() -> Result<String, String> {
    Ok(photo::get_photo_perf_mode())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            set_photo_perf_mode,
            get_photo_perf_mode,
            pick_photo_sources,
            inspect_photo_sources_cmd,
            pick_folder,
            pick_raw_profile_file,
            photo_scan,
            estimate_photo,
            photo_model_status,
            photo_download_model,
            photo_cancel_model_download,
            photo_set_model_dir,
            photo_update_raw_support,
            photo_import_raw_profile,
            photo_start,
            get_jobs,
            cancel_job,
            get_settings,
            set_offline,
            set_language,
            open_path,
            open_external_url,
            get_legal_info,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Nuthead AI for Pictures");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_photo_paths_filters_extensions() {
        let dir = std::env::temp_dir().join(format!("nuthead_pic_inspect_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let arw = dir.join("test.ARW");
        let txt = dir.join("note.txt");
        std::fs::write(&arw, b"a").unwrap();
        std::fs::write(&txt, b"b").unwrap();

        let items = inspect_photo_paths(vec![
            dir.to_string_lossy().into_owned(),
            arw.to_string_lossy().into_owned(),
            txt.to_string_lossy().into_owned(),
        ]);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].kind, "folder");
        assert_eq!(items[1].kind, "file");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn settings_persist_offline_and_language() {
        let _g = settings::test_lock();
        let dir = std::env::temp_dir().join(format!("nuthead_pic_set_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("NUTHEAD_PICTURES_TEST_DATA", &dir);

        let s = set_offline(true).await.unwrap();
        assert!(s.offline);
        let reloaded = settings::load();
        assert!(reloaded.offline);

        let s2 = set_language("de".into()).await.unwrap();
        assert_eq!(s2.language.as_deref(), Some("de"));

        let _ = set_offline(false).await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
