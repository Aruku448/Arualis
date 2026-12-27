use std::sync::Arc;
use std::time::Instant;

/// Snapshot of the currently active system media player
/// (Linux MPRIS2 D-Bus or Windows SMTC: Spotify, NetEase, QQ Music, Chrome/Edge, etc.).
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
    /// Optional in-memory cover image bytes (used by Windows SMTC thumbnails).
    pub art_bytes: Option<Arc<Vec<u8>>>,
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

/// Commands sent from the UI Dock back to the active system media player.
#[derive(Debug, Clone)]
pub enum MprisCommand {
    PlayPause,
    Next,
    Previous,
    /// Focus / raise the active media player window (Linux MPRIS2 `Raise`).
    Raise,
    /// Seek to an absolute timestamp (microseconds), with relative `Seek(offset_us)` fallback.
    #[allow(dead_code)]
    SeekTo {
        track_id: String,
        position_us: i64,
        offset_us: i64,
    },
}

/// Cross-platform system media session backend (Linux MPRIS2 / Windows SMTC / Android MediaSession).
pub struct MediaSessionBackend {
    #[cfg(target_os = "linux")]
    inner: linux_mpris::LinuxMprisBackend,
    #[cfg(target_os = "windows")]
    inner: windows_smtc::WindowsSmtcBackend,
    #[cfg(target_os = "android")]
    inner: android_media::AndroidMediaBackend,
}

impl MediaSessionBackend {
    pub fn connect() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            linux_mpris::LinuxMprisBackend::connect().map(|inner| Self { inner })
        }
        #[cfg(target_os = "windows")]
        {
            windows_smtc::WindowsSmtcBackend::connect().map(|inner| Self { inner })
        }
        #[cfg(target_os = "android")]
        {
            android_media::AndroidMediaBackend::connect().map(|inner| Self { inner })
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
        {
            None
        }
    }

    pub fn poll_active(&mut self) -> Option<MprisTrackInfo> {
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
        {
            self.inner.poll_active()
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
        {
            None
        }
    }

    pub fn send_command(&self, bus_name: &str, cmd: MprisCommand) {
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
        {
            self.inner.send_command(bus_name, cmd);
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
        {
            let _ = (bus_name, cmd);
        }
    }
}

#[cfg(target_os = "android")]
mod android_media {
    use super::*;

    pub struct AndroidMediaBackend;

    impl AndroidMediaBackend {
        pub fn connect() -> Option<Self> {
            Some(Self)
        }

        pub fn poll_active(&mut self) -> Option<MprisTrackInfo> {
            crate::android_bridge::poll_media_session()
        }

        pub fn send_command(&self, bus_name: &str, cmd: MprisCommand) {
            crate::android_bridge::send_media_command(bus_name, cmd);
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_mpris {
    use super::*;
    use std::collections::HashMap;
    use zbus::blocking::{Connection, Proxy};
    use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue};

    pub struct LinuxMprisBackend {
        conn: Connection,
        last_bus: String,
    }

    impl LinuxMprisBackend {
        pub fn connect() -> Option<Self> {
            match Connection::session() {
                Ok(conn) => Some(Self {
                    conn,
                    last_bus: String::new(),
                }),
                Err(e) => {
                    log::warn!(
                        "D-Bus session unavailable ({e}); MPRIS streaming metadata disabled."
                    );
                    None
                }
            }
        }

        pub fn poll_active(&mut self) -> Option<MprisTrackInfo> {
            let info = poll_active_mpris(&self.conn, &self.last_bus)?;
            self.last_bus.clone_from(&info.bus_name);
            Some(info)
        }

        pub fn send_command(&self, bus_name: &str, cmd: MprisCommand) {
            send_mpris_command(&self.conn, bus_name, cmd);
        }
    }

    /// Poll the user's session D-Bus for active `org.mpris.MediaPlayer2.*` players,
    /// prioritizing any player currently in `Playing` state.
    fn poll_active_mpris(conn: &Connection, last_bus: &str) -> Option<MprisTrackInfo> {
        let dbus = Proxy::new(
            conn,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
        )
        .ok()?;

        let names: Vec<String> = dbus.call("ListNames", &()).ok()?;
        let players = names
            .iter()
            .filter(|n| n.starts_with("org.mpris.MediaPlayer2."))
            .filter_map(|name| read_player_info(conn, name));
        select_player(players, last_bus)
    }

    // D-Bus enumeration order is unrelated to playback. Keep the paused
    // session for both the cover and the next transport command.
    fn select_player(
        players: impl Iterator<Item = (MprisTrackInfo, bool)>,
        last_bus: &str,
    ) -> Option<MprisTrackInfo> {
        let mut fallback = None;
        for (info, paused) in players {
            if info.is_playing {
                return Some(info);
            }
            let rank = (paused, info.bus_name == last_bus, !info.title.is_empty());
            if fallback.as_ref().is_none_or(|(best, _)| rank > *best) {
                fallback = Some((rank, info));
            }
        }
        fallback.map(|(_, info)| info)
    }

    #[test]
    fn pause_keeps_cover_and_transport_target_until_another_player_starts() {
        let player = |name: &str, status: &str, title: &str| {
            let info = MprisTrackInfo {
                bus_name: name.into(),
                player_name: name.into(),
                track_id: String::new(),
                is_playing: status == "Playing",
                title: title.into(),
                artist: String::new(),
                album: String::new(),
                art_url: format!("file:///{name}"),
                art_bytes: None,
                mpris_url: String::new(),
                length_sec: 0.0,
                position_sec: 0.0,
                playback_rate: 1.0,
                captured_at: Instant::now(),
            };
            (info, status == "Paused")
        };
        let music = player("music", "Paused", "Song");
        let stopped = player("browser", "Stopped", "");
        let paused = player("browser", "Paused", "Video");
        for (other, previous) in [(stopped, ""), (paused, "music")] {
            let selected = select_player([other, music.clone()].into_iter(), previous).unwrap();
            assert_eq!(selected.bus_name, "music");
            assert_eq!(selected.title, "Song");
            assert_eq!(selected.art_url, "file:///music");
        }
        let playing = player("browser", "Playing", "Video");
        let selected = select_player([music, playing].into_iter(), "music").unwrap();
        assert_eq!(selected.bus_name, "browser");
    }

    fn send_mpris_command(conn: &Connection, bus_name: &str, cmd: MprisCommand) {
        match cmd {
            MprisCommand::Raise => {
                let mut desktop_entry = String::new();
                if let Ok(proxy) = Proxy::new(
                    conn,
                    bus_name,
                    "/org/mpris/MediaPlayer2",
                    "org.mpris.MediaPlayer2",
                ) {
                    if let Ok(entry) = proxy.get_property::<String>("DesktopEntry") {
                        desktop_entry = entry;
                    }
                    let _: Result<(), _> = proxy.call("Raise", &());
                }
                // Many Linux players (browsers, Electron music apps, Wayland/KWin) ignore or
                // restrict MPRIS2 `Raise()`. Fall back to desktop launcher / window activation!
                let candidate = if !desktop_entry.trim().is_empty() {
                    desktop_entry.trim().to_string()
                } else {
                    bus_name
                        .strip_prefix("org.mpris.MediaPlayer2.")
                        .unwrap_or(bus_name)
                        .split('.')
                        .next()
                        .unwrap_or("")
                        .to_string()
                };
                if !candidate.is_empty() {
                    let entry_desktop = if candidate.ends_with(".desktop") {
                        candidate.clone()
                    } else {
                        format!("{candidate}.desktop")
                    };
                    let ok_wmctrl = std::process::Command::new("wmctrl")
                        .args(["-xa", &candidate])
                        .status()
                        .map(|s| s.success())
                        .unwrap_or(false);
                    if !ok_wmctrl {
                        let launched = std::process::Command::new("gtk-launch")
                            .arg(&entry_desktop)
                            .spawn()
                            .is_ok();
                        if !launched {
                            let _ = std::process::Command::new("kstart")
                                .args(["--application", &entry_desktop])
                                .spawn()
                                .or_else(|_| {
                                    std::process::Command::new("kioclient")
                                        .args(["exec", &entry_desktop])
                                        .spawn()
                                });
                        }
                    }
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
                        proxy
                            .call::<_, _, ()>("SetPosition", &(path, position_us))
                            .is_ok()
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

    fn read_player_info(conn: &Connection, bus_name: &str) -> Option<(MprisTrackInfo, bool)> {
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

        let info = MprisTrackInfo {
            bus_name: bus_name.to_string(),
            player_name,
            track_id,
            is_playing,
            title,
            artist,
            album,
            art_url,
            art_bytes: None,
            mpris_url,
            length_sec: (length_us.max(0) as f64) / 1_000_000.0,
            position_sec: (position_us.max(0) as f64) / 1_000_000.0,
            playback_rate: 1.0,
            captured_at: Instant::now(),
        };
        Some((info, status == "Paused"))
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
}

#[cfg(target_os = "windows")]
mod windows_smtc {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    use windows::Media::Control::{
        GlobalSystemMediaTransportControlsSession,
        GlobalSystemMediaTransportControlsSessionManager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus,
    };
    use windows::Storage::Streams::{DataReader, IRandomAccessStreamReference};
    use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};

    /// Seconds between Windows FILETIME epoch (1601-01-01) and Unix epoch (1970-01-01).
    const FILETIME_UNIX_DIFF_SECS: i64 = 11_644_473_600;

    struct ComGuard;
    impl Drop for ComGuard {
        fn drop(&mut self) {
            unsafe { CoUninitialize() };
        }
    }

    pub struct WindowsSmtcBackend {
        _com: ComGuard,
        manager: GlobalSystemMediaTransportControlsSessionManager,
        selected_session: Option<GlobalSystemMediaTransportControlsSession>,
        last_thumb_key: String,
        cached_art_url: String,
        cached_art_bytes: Option<Arc<Vec<u8>>>,
    }

    impl WindowsSmtcBackend {
        pub fn connect() -> Option<Self> {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr.is_err() {
                log::warn!("COM init failed ({hr:?}); Windows SMTC disabled.");
                return None;
            }
            let com = ComGuard;
            let req = match GlobalSystemMediaTransportControlsSessionManager::RequestAsync() {
                Ok(op) => op,
                Err(e) => {
                    log::warn!("Windows SMTC RequestAsync failed ({e}); metadata disabled.");
                    return None;
                }
            };
            let manager = match req.get() {
                Ok(m) => m,
                Err(e) => {
                    log::warn!("Windows SMTC SessionManager unavailable ({e}); metadata disabled.");
                    return None;
                }
            };
            log::info!("Windows SMTC SessionManager connected.");
            Some(Self {
                _com: com,
                manager,
                selected_session: None,
                last_thumb_key: String::new(),
                cached_art_url: String::new(),
                cached_art_bytes: None,
            })
        }

        pub fn poll_active(&mut self) -> Option<MprisTrackInfo> {
            let session = self.select_best_session()?;
            let bus_name = session
                .SourceAppUserModelId()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            let player_name = friendly_app_name(&bus_name);

            let is_playing = session
                .GetPlaybackInfo()
                .and_then(|pi| pi.PlaybackStatus())
                .map(|st| st == GlobalSystemMediaTransportControlsSessionPlaybackStatus::Playing)
                .unwrap_or(false);

            let props = session
                .TryGetMediaPropertiesAsync()
                .ok()
                .and_then(|op| op.get().ok())?;

            let title = props
                .Title()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            let artist = props
                .Artist()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            let album = props
                .AlbumTitle()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();

            let (length_sec, position_sec) = read_timeline(&session, is_playing);

            // Only read the thumbnail stream when the active track changes (avoids 150ms IO churn)
            let thumb_key = format!("{bus_name}|{title}|{artist}|{album}");
            if thumb_key != self.last_thumb_key {
                self.last_thumb_key = thumb_key;
                if let Ok(thumb_ref) = props.Thumbnail() {
                    if let Some(bytes) = read_thumbnail_bytes(&thumb_ref) {
                        let hash = fnv1a_bytes(&bytes);
                        self.cached_art_url = format!("smtc://{hash:016x}");
                        self.cached_art_bytes = Some(Arc::new(bytes));
                    } else {
                        self.cached_art_url.clear();
                        self.cached_art_bytes = None;
                    }
                } else {
                    self.cached_art_url.clear();
                    self.cached_art_bytes = None;
                }
            }

            self.selected_session = Some(session);
            Some(MprisTrackInfo {
                bus_name,
                player_name,
                track_id: String::new(),
                is_playing,
                title,
                artist,
                album,
                art_url: self.cached_art_url.clone(),
                art_bytes: self.cached_art_bytes.clone(),
                mpris_url: String::new(),
                length_sec,
                position_sec,
                playback_rate: 1.0,
                captured_at: Instant::now(),
            })
        }

        pub fn send_command(&self, bus_name: &str, cmd: MprisCommand) {
            // Multiple tabs can share an app ID. Control the exact session just polled.
            let Some(session) = self.selected_session.as_ref() else {
                return;
            };
            match cmd {
                MprisCommand::PlayPause => {
                    if let Ok(op) = session.TryTogglePlayPauseAsync() {
                        let _ = op.get();
                    }
                }
                MprisCommand::Next => {
                    if let Ok(op) = session.TrySkipNextAsync() {
                        let _ = op.get();
                    }
                }
                MprisCommand::Previous => {
                    if let Ok(op) = session.TrySkipPreviousAsync() {
                        let _ = op.get();
                    }
                }
                MprisCommand::SeekTo { position_us, .. } => {
                    // WinRT SMTC playback position uses 100-nanosecond ticks
                    let pos_100ns = position_us.max(0).saturating_mul(10);
                    if let Ok(op) = session.TryChangePlaybackPositionAsync(pos_100ns) {
                        let _ = op.get();
                    }
                }
                MprisCommand::Raise => {
                    let app_id = session
                        .SourceAppUserModelId()
                        .map(|s| s.to_string_lossy())
                        .unwrap_or_else(|_| bus_name.to_string());
                    let trimmed = app_id.trim();
                    if !trimmed.is_empty() {
                        if trimmed.contains('!') {
                            // UWP / MSIX packaged app (e.g., Spotify, Apple Music)
                            let target = format!("shell:AppsFolder\\{trimmed}");
                            let _ = std::process::Command::new("explorer.exe")
                                .arg(&target)
                                .spawn();
                        } else {
                            // Classic Win32 desktop app: native EnumWindows + SetForegroundWindow (< 1 ms, zero child process!)
                            let exe_name = std::path::Path::new(trimmed)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(trimmed);
                            raise_win32_process_window(exe_name);
                        }
                    }
                }
            }
        }

        fn select_best_session(&self) -> Option<GlobalSystemMediaTransportControlsSession> {
            use GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status;

            let current = self.manager.GetCurrentSession().ok();
            let Ok(sessions) = self.manager.GetSessions() else {
                return current;
            };
            let mut fallback = None;
            for i in 0..sessions.Size().unwrap_or(0) {
                let Ok(session) = sessions.GetAt(i) else {
                    continue;
                };
                let status = session
                    .GetPlaybackInfo()
                    .and_then(|p| p.PlaybackStatus())
                    .ok();
                if status == Some(Status::Playing) {
                    return Some(session);
                }
                let rank = (
                    status == Some(Status::Paused),
                    self.selected_session.as_ref() == Some(&session),
                    current.as_ref() == Some(&session),
                );
                if fallback.as_ref().is_none_or(|(best, _)| rank > *best) {
                    fallback = Some((rank, session));
                }
            }
            fallback.map(|(_, session)| session).or(current)
        }
    }

    fn raise_win32_process_window(target_exe: &str) {
        use std::collections::HashSet;
        use windows::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM};
        use windows::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        use windows::Win32::UI::WindowsAndMessaging::{
            EnumWindows, GetWindowThreadProcessId, IsIconic, IsWindowVisible, SetForegroundWindow,
            ShowWindow, SW_RESTORE, SW_SHOW,
        };

        let target_lower = target_exe.trim().to_ascii_lowercase();
        let target_with_exe = if target_lower.ends_with(".exe") {
            target_lower.clone()
        } else {
            format!("{target_lower}.exe")
        };

        let mut pids: HashSet<u32> = HashSet::new();
        unsafe {
            let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else {
                return;
            };
            let mut entry = PROCESSENTRY32W {
                dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
                ..Default::default()
            };
            if Process32FirstW(snap, &mut entry).is_ok() {
                loop {
                    let end = entry
                        .szExeFile
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(entry.szExeFile.len());
                    let name =
                        String::from_utf16_lossy(&entry.szExeFile[..end]).to_ascii_lowercase();
                    if name == target_lower || name == target_with_exe {
                        pids.insert(entry.th32ProcessID);
                    }
                    if Process32NextW(snap, &mut entry).is_err() {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }
        if pids.is_empty() {
            return;
        }

        struct SearchCtx<'a> {
            pids: &'a HashSet<u32>,
            found: HWND,
        }
        unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let ctx = &mut *(lparam.0 as *mut SearchCtx<'_>);
            if !IsWindowVisible(hwnd).as_bool() {
                return BOOL(1);
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if ctx.pids.contains(&pid) {
                ctx.found = hwnd;
                return BOOL(0);
            }
            BOOL(1)
        }

        let mut ctx = SearchCtx {
            pids: &pids,
            found: HWND::default(),
        };
        unsafe {
            let _ = EnumWindows(Some(enum_cb), LPARAM(&mut ctx as *mut _ as isize));
            if !ctx.found.0.is_null() {
                let cmd = if IsIconic(ctx.found).as_bool() {
                    SW_RESTORE
                } else {
                    SW_SHOW
                };
                let _ = ShowWindow(ctx.found, cmd);
                let _ = SetForegroundWindow(ctx.found);
            }
        }
    }

    fn read_timeline(
        session: &GlobalSystemMediaTransportControlsSession,
        is_playing: bool,
    ) -> (f64, f64) {
        let Ok(tl) = session.GetTimelineProperties() else {
            return (0.0, 0.0);
        };
        let end_100ns = tl.EndTime().map(|t| t.Duration).unwrap_or(0);
        let pos_100ns = tl.Position().map(|t| t.Duration).unwrap_or(0);
        let length_sec = (end_100ns.max(0) as f64) / 10_000_000.0;
        let mut pos_sec = (pos_100ns.max(0) as f64) / 10_000_000.0;

        // Many Windows players only update SMTC Timeline on track change/seek;
        // extrapolate from LastUpdatedTime when playing so lyrics stay tightly locked.
        if is_playing {
            if let Ok(last_upd) = tl.LastUpdatedTime() {
                let upd_100ns = last_upd.UniversalTime;
                if upd_100ns > 0 {
                    if let Ok(since_unix) = SystemTime::now().duration_since(UNIX_EPOCH) {
                        let now_100ns = (since_unix.as_secs() as i64 + FILETIME_UNIX_DIFF_SECS)
                            .saturating_mul(10_000_000)
                            + (since_unix.subsec_nanos() as i64 / 100);
                        let delta_sec = (now_100ns - upd_100ns) as f64 / 10_000_000.0;
                        if (-2.0..=3600.0).contains(&delta_sec) {
                            pos_sec += delta_sec.max(0.0);
                        }
                    }
                }
            }
        }
        if length_sec > 0.0 {
            pos_sec = pos_sec.clamp(0.0, length_sec);
        }
        (length_sec, pos_sec)
    }

    fn read_thumbnail_bytes(thumb_ref: &IRandomAccessStreamReference) -> Option<Vec<u8>> {
        let stream = thumb_ref.OpenReadAsync().ok()?.get().ok()?;
        let size = stream.Size().ok()?;
        if size == 0 || size > 16 * 1024 * 1024 {
            return None;
        }
        let size_u32 = size as u32;
        let reader = DataReader::CreateDataReader(&stream).ok()?;
        let loaded = reader.LoadAsync(size_u32).ok()?.get().ok()?;
        if loaded == 0 {
            return None;
        }
        let mut buf = vec![0u8; loaded as usize];
        reader.ReadBytes(&mut buf).ok()?;
        Some(buf)
    }

    fn friendly_app_name(aumid: &str) -> String {
        let tail = aumid.rsplit(['\\', '/', '!']).next().unwrap_or(aumid);
        let stripped = tail
            .strip_suffix(".exe")
            .or_else(|| tail.strip_suffix(".EXE"))
            .unwrap_or(tail);
        if stripped.is_empty() {
            "Player".to_string()
        } else {
            stripped.to_string()
        }
    }

    fn fnv1a_bytes(data: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
}
