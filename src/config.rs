use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::dsp::PrismatonConfig;
use crate::visual::VisualConfig;

/// Persistent user configuration saved to `~/.config/arualis/config.json`.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub visual: VisualConfig,
    pub dsp: PrismatonConfig,
    /// Per-audio-device calibrated delay profiles in milliseconds (e.g. `"bluetooth:AirPods": 210.0`).
    pub device_latency_profiles: BTreeMap<String, f32>,
}

impl AppConfig {
    /// Migrate the former desktop-wide delay only for the first identifiable
    /// output. A new endpoint must not inherit the last device's calibration.
    pub fn initial_delay_ms(&self, device: &str) -> f32 {
        let profiles = &self.device_latency_profiles;
        let delay = if profiles.is_empty() {
            self.visual.audio_sync_delay_ms
        } else if profiles.len() == 1 && profiles.contains_key("default") {
            profiles["default"]
        } else {
            profiles.get(device).copied().unwrap_or_default()
        };
        delay.clamp(0.0, 500.0)
    }

    pub fn config_path() -> Option<PathBuf> {
        #[cfg(target_os = "windows")]
        {
            if let Ok(appdata) = std::env::var("APPDATA") {
                if !appdata.trim().is_empty() {
                    return Some(PathBuf::from(appdata).join("arualis").join("config.json"));
                }
            }
            return std::env::var("USERPROFILE")
                .ok()
                .filter(|h| !h.trim().is_empty())
                .map(|h| {
                    PathBuf::from(h)
                        .join(".config")
                        .join("arualis")
                        .join("config.json")
                });
        }
        #[cfg(target_os = "android")]
        {
            return crate::android_bridge::internal_data_dir().map(|d| d.join("config.json"));
        }
        #[cfg(not(any(target_os = "windows", target_os = "android")))]
        {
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
                log::warn!(
                    "Invalid config at {} ({e}); using defaults.",
                    path.display()
                );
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
                // `std::fs::rename` replaces an existing destination atomically on both
                // Unix and Windows (MoveFileExW with MOVEFILE_REPLACE_EXISTING), so the
                // old remove-then-rename fallback is unnecessary and would break atomicity.
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }
}

#[test]
fn migrate_default_delay_only_until_a_device_is_known() {
    let mut cfg = AppConfig::default();
    cfg.visual.audio_sync_delay_ms = 25.;
    assert_eq!(cfg.initial_delay_ms("usb"), 25.);
    cfg.device_latency_profiles.insert("default".into(), 145.);
    assert_eq!(cfg.initial_delay_ms("usb"), 145.);
    cfg.device_latency_profiles.insert("usb".into(), 32.);
    assert_eq!(cfg.initial_delay_ms("usb"), 32.);
    assert_eq!(cfg.initial_delay_ms("speaker"), 0.);
}
