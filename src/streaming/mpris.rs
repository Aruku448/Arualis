use std::collections::HashMap;
use std::time::Instant;

use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue};

/// Snapshot of the currently active Linux MPRIS2 media player
/// (YesPlayMusic, Spotify, Firefox/Chrome, SPlayer, LX Music, QQ Music, etc.).
#[derive(Debug, Clone)]
pub struct MprisTrackInfo {
    pub bus_name: String,
    pub player_name: String,
    pub track_id: String,
    pub is_playing: bool,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub art_url: String,
    pub mpris_url: String,
    pub length_sec: f64,
    pub position_sec: f64,
    pub playback_rate: f64,
    pub captured_at: Instant,
}

impl MprisTrackInfo {
    /// Smoothly interpolated playback position using the monotonic PLL clock rate.
    pub fn interpolated_position(&self) -> f64 {
        let raw = if self.is_playing {
            self.position_sec + self.captured_at.elapsed().as_secs_f64() * self.playback_rate
        } else {
            self.position_sec
        };
        if self.length_sec > 0.0 {
            raw.clamp(0.0, self.length_sec)
        } else {
            raw.max(0.0)
        }
    }

    pub fn track_key(&self) -> String {
        format!("{}|{}|{}", self.title, self.artist, self.art_url)
    }
}

/// Commands sent from the UI Dock back to the active MPRIS2 player.
#[derive(Debug, Clone)]
pub enum MprisCommand {
    PlayPause,
    Next,
    Previous,
    /// Focus / raise the active media player window via `org.mpris.MediaPlayer2.Raise`.
    Raise,
    /// Seek to an absolute timestamp (microseconds), with relative `Seek(offset_us)` fallback.
    SeekTo {
        track_id: String,
        position_us: i64,
        offset_us: i64,
    },
}

/// Poll the user's session D-Bus for active `org.mpris.MediaPlayer2.*` players,
/// prioritizing any player currently in `Playing` state.
pub fn poll_active_mpris(conn: &Connection) -> Option<MprisTrackInfo> {
    let dbus = Proxy::new(
        conn,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
    )
    .ok()?;

    let names: Vec<String> = dbus.call("ListNames", &()).ok()?;
    let players: Vec<String> = names
        .into_iter()
        .filter(|n| n.starts_with("org.mpris.MediaPlayer2."))
        .collect();

    let mut fallback: Option<MprisTrackInfo> = None;

    for bus_name in players {
        if let Some(info) = read_player_info(conn, &bus_name) {
            if info.is_playing {
                return Some(info);
            }
            if fallback.is_none() {
                fallback = Some(info);
            }
        }
    }
    fallback
}

pub fn send_mpris_command(conn: &Connection, bus_name: &str, cmd: MprisCommand) {
    match cmd {
        MprisCommand::Raise => {
            if let Ok(proxy) = Proxy::new(
                conn,
                bus_name,
                "/org/mpris/MediaPlayer2",
                "org.mpris.MediaPlayer2",
            ) {
                let _: Result<(), _> = proxy.call("Raise", &());
            }
        }
        MprisCommand::SeekTo {
            track_id,
            position_us,
            offset_us,
        } => {
            if let Ok(proxy) = Proxy::new(
                conn,
                bus_name,
                "/org/mpris/MediaPlayer2",
                "org.mpris.MediaPlayer2.Player",
            ) {
                let set_ok = if let Ok(path) = ObjectPath::try_from(track_id.as_str()) {
                    proxy.call::<_, _, ()>("SetPosition", &(path, position_us)).is_ok()
                } else {
                    false
                };
                if !set_ok {
                    let _: Result<(), _> = proxy.call("Seek", &(offset_us,));
                }
            }
        }
        MprisCommand::PlayPause | MprisCommand::Next | MprisCommand::Previous => {
            if let Ok(proxy) = Proxy::new(
                conn,
                bus_name,
                "/org/mpris/MediaPlayer2",
                "org.mpris.MediaPlayer2.Player",
            ) {
                let method = match cmd {
                    MprisCommand::PlayPause => "PlayPause",
                    MprisCommand::Next => "Next",
                    MprisCommand::Previous => "Previous",
                    MprisCommand::Raise | MprisCommand::SeekTo { .. } => unreachable!(),
                };
                let _: Result<(), _> = proxy.call(method, &());
            }
        }
    }
}

fn read_player_info(conn: &Connection, bus_name: &str) -> Option<MprisTrackInfo> {
    let proxy = Proxy::new(
        conn,
        bus_name,
        "/org/mpris/MediaPlayer2",
        "org.mpris.MediaPlayer2.Player",
    )
    .ok()?;

    let status: String = proxy.get_property("PlaybackStatus").unwrap_or_default();
    let is_playing = status == "Playing";

    let position_us: i64 = proxy.get_property("Position").unwrap_or(0);
    let metadata: HashMap<String, OwnedValue> = proxy.get_property("Metadata").ok()?;

    let track_id = get_track_id(&metadata).unwrap_or_default();
    let title = get_string(&metadata, "xesam:title").unwrap_or_default();
    let artist = get_string_array(&metadata, "xesam:artist")
        .map(|v| v.join(", "))
        .or_else(|| get_string(&metadata, "xesam:artist"))
        .unwrap_or_default();
    let album = get_string(&metadata, "xesam:album").unwrap_or_default();
    let art_url = get_string(&metadata, "mpris:artUrl").unwrap_or_default();
    let mpris_url = get_string(&metadata, "xesam:url").unwrap_or_default();
    let length_us = get_i64(&metadata, "mpris:length").unwrap_or(0);

    let player_name = bus_name
        .trim_start_matches("org.mpris.MediaPlayer2.")
        .split('.')
        .next()
        .unwrap_or("Player")
        .to_string();

    Some(MprisTrackInfo {
        bus_name: bus_name.to_string(),
        player_name,
        track_id,
        is_playing,
        title,
        artist,
        album,
        art_url,
        mpris_url,
        length_sec: (length_us.max(0) as f64) / 1_000_000.0,
        position_sec: (position_us.max(0) as f64) / 1_000_000.0,
        playback_rate: 1.0,
        captured_at: Instant::now(),
    })
}

fn get_track_id(map: &HashMap<String, OwnedValue>) -> Option<String> {
    let val = map.get("mpris:trackid")?;
    if let Ok(p) = OwnedObjectPath::try_from(val.try_clone().ok()?) {
        return Some(p.to_string());
    }
    String::try_from(val.try_clone().ok()?).ok()
}

fn get_string(map: &HashMap<String, OwnedValue>, key: &str) -> Option<String> {
    let val = map.get(key)?;
    String::try_from(val.try_clone().ok()?).ok()
}

fn get_string_array(map: &HashMap<String, OwnedValue>, key: &str) -> Option<Vec<String>> {
    let val = map.get(key)?;
    Vec::<String>::try_from(val.try_clone().ok()?).ok()
}

fn get_i64(map: &HashMap<String, OwnedValue>, key: &str) -> Option<i64> {
    let val = map.get(key)?;
    if let Ok(v) = i64::try_from(val.try_clone().ok()?) {
        return Some(v);
    }
    if let Ok(v) = u64::try_from(val.try_clone().ok()?) {
        return Some(v as i64);
    }
    None
}
