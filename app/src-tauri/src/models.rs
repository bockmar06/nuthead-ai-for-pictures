use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProgressEvent {
    pub progress: f64,
    pub stage: String,
    pub message: String,
    pub done: bool,
    pub error: Option<String>,
    pub saved_file_path: Option<String>,
    #[serde(default)]
    pub estimated_remaining_secs: Option<f64>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrollSourceEntry {
    pub id: String,
    pub path: String,
    pub name: String,
    /// `"folder" | "file"`
    pub kind: String,
    #[serde(default = "default_true")]
    pub recursive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoFilters {
    #[serde(default)]
    pub include_names: Vec<String>,
    #[serde(default)]
    pub exclude_names: Vec<String>,
    #[serde(default)]
    pub include_orientations: Vec<String>,
    #[serde(default)]
    pub cameras: Vec<String>,
    #[serde(default = "default_photo_source_mode")]
    pub source_mode: String,
}

impl Default for PhotoFilters {
    fn default() -> Self {
        Self {
            include_names: Vec::new(),
            exclude_names: Vec::new(),
            include_orientations: Vec::new(),
            cameras: Vec::new(),
            source_mode: default_photo_source_mode(),
        }
    }
}

fn default_photo_source_mode() -> String {
    "raw_prefer".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoCullingConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_photo_sensitivity")]
    pub sensitivity: String,
    #[serde(default = "default_true")]
    pub drop_blurry: bool,
    #[serde(default = "default_true")]
    pub drop_blinks: bool,
    #[serde(default = "default_true")]
    pub group_bursts: bool,
    #[serde(default = "default_one_u32")]
    pub burst_keep_count: u32,
    #[serde(default)]
    pub min_focus: f64,
}

fn default_one_u32() -> u32 {
    1
}

impl Default for PhotoCullingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sensitivity: "balanced".to_string(),
            drop_blurry: true,
            drop_blinks: true,
            group_bursts: true,
            burst_keep_count: 1,
            min_focus: 0.0,
        }
    }
}

fn default_photo_sensitivity() -> String {
    "balanced".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoNamingConfig {
    #[serde(default = "default_photo_prefix")]
    pub prefix: String,
    #[serde(default = "default_photo_separator")]
    pub separator: String,
    #[serde(default = "default_photo_digits")]
    pub digits: u8,
    #[serde(default = "default_photo_start_number")]
    pub start_number: u32,
}

impl Default for PhotoNamingConfig {
    fn default() -> Self {
        Self {
            prefix: "Event".to_string(),
            separator: "_".to_string(),
            digits: 4,
            start_number: 1,
        }
    }
}

fn default_photo_prefix() -> String {
    "Event".to_string()
}

fn default_photo_separator() -> String {
    "_".to_string()
}

fn default_photo_digits() -> u8 {
    4
}

fn default_photo_start_number() -> u32 {
    1
}

fn default_photo_engine() -> String {
    "flux2_local".to_string()
}

fn default_photo_strength() -> f64 {
    0.80
}

fn default_ui_language() -> String {
    "en".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoConfig {
    pub sources: Vec<BrollSourceEntry>,
    #[serde(default)]
    pub output_path: String,
    #[serde(default)]
    pub project_name: String,
    #[serde(default)]
    pub filters: PhotoFilters,
    #[serde(default)]
    pub culling: PhotoCullingConfig,
    /// `"flux2_local" | "cull_only"`
    #[serde(default = "default_photo_engine")]
    pub engine: String,
    #[serde(default)]
    pub perf_mode: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default = "default_photo_strength")]
    pub strength: f64,
    #[serde(default = "default_true")]
    pub allow_crop: bool,
    #[serde(default)]
    pub export_tiff: bool,
    #[serde(default)]
    pub naming: PhotoNamingConfig,
    #[serde(default = "default_ui_language")]
    pub ui_language: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectJobSummary {
    pub job_id: String,
    pub title: String,
    pub engine: String,
    /// `"running" | "done" | "error" | "cancelled"`
    pub status: String,
    pub progress: f64,
    pub stage: String,
    pub message: String,
    pub created_at_ms: i64,
    pub finished_at_ms: Option<i64>,
    pub estimated_total_secs: f64,
    pub estimated_remaining_secs: Option<f64>,
    pub saved_file_path: Option<String>,
    pub output_folder_path: Option<String>,
    pub error: Option<String>,
}
