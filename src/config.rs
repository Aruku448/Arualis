use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::dsp::PrismatonConfig;
use crate::visual::VisualConfig;

/// Persistent user configuration saved to `~/.config/arualis/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub visual: VisualConfig,
    pub dsp: PrismatonConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            visual: VisualConfig::default(),
            dsp: PrismatonConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn config_path() -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.trim().is_empty() {
                return Some(PathBuf::from(xdg).join("arualis/config.json"));
            }
        }
        std::env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .map(|h| PathBuf::from(h).join(".config/arualis/config.json"))
    }

    /// Load saved user settings, falling back cleanly to defaults if missing or invalid.
    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(cfg) => {
                log::info!("Loaded user config from {}", path.display());
                cfg
            }
            Err(e) => {
                log::warn!("Invalid config at {} ({e}); using defaults.", path.display());
                Self::default()
            }
        }
    }

    /// Persist user settings atomically so crashes never leave a half-written JSON file.
    pub fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, &json).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }
}
