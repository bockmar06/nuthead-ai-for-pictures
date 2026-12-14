use std::path::PathBuf;

use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub offline: bool,
    pub language: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            offline: false,
            language: None,
        }
    }
}

pub static NETWORK: Lazy<RwLock<Settings>> = Lazy::new(|| RwLock::new(load()));

pub fn app_support_dir() -> PathBuf {
    #[cfg(test)]
    {
        if let Some(dir) = std::env::var_os("NUTHEAD_PICTURES_TEST_DATA") {
            return PathBuf::from(dir);
        }
        return std::env::temp_dir().join("nuthead-ai-pictures-test-data");
    }
    #[cfg(not(test))]
    {
        if let Some(dir) = std::env::var_os("NUTHEAD_PICTURES_DATA_DIR") {
            return PathBuf::from(dir);
        }
        dirs::data_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("Nuthead AI for Pictures")
    }
}

fn settings_file() -> PathBuf {
    app_support_dir().join("settings.json")
}

pub fn load() -> Settings {
    let p = settings_file();
    let Ok(raw) = std::fs::read_to_string(&p) else {
        return Settings::default();
    };
    serde_json::from_str::<Settings>(&raw).unwrap_or_default()
}

pub fn save(s: &Settings) -> Result<(), String> {
    let p = settings_file();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = p.with_extension("json.tmp");
    let data = serde_json::to_vec_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, data).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &p).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
pub fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: once_cell::sync::Lazy<std::sync::Mutex<()>> =
        once_cell::sync::Lazy::new(|| std::sync::Mutex::new(()));
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
