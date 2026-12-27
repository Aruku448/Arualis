use crate::streaming::lyrics::{parse_ttml, SyncedLyrics};
use quick_xml::{
    escape::{partial_escape, unescape},
    events::{BytesStart, Event},
    Reader,
};
use std::{
    io,
    ops::Range,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

struct Translation {
    range: Range<usize>,
    text: String,
}

fn is_translation(tag: &BytesStart<'_>) -> Option<bool> {
    let mut found = false;
    for attr in tag.attributes() {
        let attr = attr.ok()?;
        if attr.key.as_ref() == b"ttm:role" {
            found = attr.value.as_ref() == b"x-translation";
        }
    }
    Some(found)
}

/// Bind each translation to its own paragraph before sorting by playback time.
/// Playback accepts more TTML variants than we can safely edit in place.
fn editable_ttml(source: &str) -> Option<(SyncedLyrics, Vec<Translation>)> {
    // Reader offsets exclude the BOM. Replacement ranges include it.
    let xml = source.trim_start_matches('\u{feff}');
    let base = source.len() - xml.len();
    let mut reader = Reader::from_str(xml);
    let mut pairs = Vec::new();
    let mut depth = 0usize;
    let mut paragraph = None;
    let mut translation = None;
    loop {
        let pos = reader.buffer_position() as usize;
        match reader.read_event().ok()? {
            Event::Start(tag) => {
                if tag.name().as_ref() == b"p" {
                    if paragraph.is_some() {
                        return None;
                    }
                    paragraph = Some((pos, depth));
                } else if tag.name().as_ref() == b"span" && is_translation(&tag)? {
                    // Only one plain-text, direct child is unambiguous.
                    if translation.is_some() || depth != paragraph?.1 + 1 {
                        return None;
                    }
                    let span = reader.read_to_end(tag.name()).ok()?;
                    let range = base + span.start as usize..base + span.end as usize;
                    let raw = source.get(range.clone())?;
                    if raw.contains('<') {
                        return None;
                    }
                    translation = Some(Translation {
                        range,
                        text: unescape(raw).ok()?.trim().to_owned(),
                    });
                    continue;
                }
                depth += 1;
            }
            Event::Empty(tag) if tag.name().as_ref() == b"span" && is_translation(&tag)? => {
                return None;
            }
            Event::End(tag) => {
                depth = depth.checked_sub(1)?;
                if tag.name().as_ref() == b"p" {
                    let (start, _) = paragraph.take()?;
                    let body = xml.get(start..reader.buffer_position() as usize)?;
                    let mut parsed = parse_ttml(body);
                    let row = translation.take()?;
                    let line = parsed.lines.pop()?;
                    if !parsed.lines.is_empty()
                        || line.translation.as_deref().unwrap_or_default() != row.text
                    {
                        return None;
                    }
                    pairs.push((line, row));
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    if depth != 0 || pairs.is_empty() {
        return None;
    }
    pairs.sort_by(|a, b| a.0.time_sec.total_cmp(&b.0.time_sec));
    let (lines, rows) = pairs.into_iter().unzip();
    Some((
        SyncedLyrics {
            lines,
            ..Default::default()
        },
        rows,
    ))
}

/// Only probe the sidecar when the audio path changes. A failed save keeps
/// the old editor and its unsaved text alive even if playback moves on.
#[derive(Default)]
pub(crate) struct EditorSession {
    enabled: bool,
    track: Option<PathBuf>,
    editor: Option<LyricEditor>,
}

impl EditorSession {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Default::default()
        }
    }

    fn is_enabled(&self, _path: &Path) -> bool {
        #[cfg(feature = "kairo")]
        if _path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .is_some_and(|name| name == "verses-iii-player" || name == "verses-iv-player")
        {
            return true;
        }
        self.enabled
    }

    pub fn flush(&mut self) -> Result<(), String> {
        if let Some(editor) = &mut self.editor {
            if let Err(error) = editor.save(true) {
                editor.open = true;
                return Err(format!("歌词保存失败 · {error}"));
            }
        }
        Ok(())
    }

    /// True requests an in-place refresh of the current lyrics.
    pub fn update(&mut self, track: Option<&Path>) -> Result<bool, String> {
        if self.track.as_deref() == track {
            return match &mut self.editor {
                Some(editor) => editor
                    .save(!editor.open)
                    .map_err(|e| format!("歌词保存失败 · {e}")),
                None => Ok(false),
            };
        }
        self.flush()?;
        self.track = track.map(Path::to_owned);
        self.editor = None;
        if let Some(path) = track.filter(|path| self.is_enabled(path)) {
            self.editor = LyricEditor::load(path.with_extension("ttml"))
                .map_err(|e| format!("歌词打开失败 · {e}"))?;
        }
        Ok(false)
    }

    pub fn show(&mut self, ctx: &egui::Context, position: f64) {
        if let Some(editor) = &mut self.editor {
            if editor.open {
                editor.show(ctx, position);
            }
        }
    }
}

struct LyricEditor {
    path: PathBuf,
    source: String,
    rows: Vec<Translation>,
    lyrics: SyncedLyrics,
    changed: Option<Instant>,
    open: bool,
}

impl LyricEditor {
    fn load(path: PathBuf) -> io::Result<Option<Self>> {
        let source = std::fs::read_to_string(&path)?;
        let Some((lyrics, rows)) = editable_ttml(&source) else {
            return Ok(None);
        };
        Ok(Some(Self {
            path,
            source,
            rows,
            lyrics,
            changed: None,
            open: true,
        }))
    }

    fn show(&mut self, ctx: &egui::Context, position: f64) {
        let title = self
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let active = self.lyrics.active_index_at(position);
        egui::Window::new(format!("中文歌词 · {title}"))
            .open(&mut self.open)
            .default_width(480.)
            .default_height(420.)
            .show(ctx, |ui| {
                ui.label("修改后自动保存 · 仅编辑中文");
                if let Some(i) = active {
                    ui.label(format!("当前唱句　{} / {}", i + 1, self.rows.len()));
                }
                egui::ScrollArea::vertical()
                    .max_height(540.)
                    .show(ui, |ui| {
                        for (i, (row, line)) in
                            self.rows.iter_mut().zip(&self.lyrics.lines).enumerate()
                        {
                            ui.separator();
                            let label = format!(
                                "{:02}:{:04.1}　{}",
                                line.time_sec as u64 / 60,
                                line.time_sec % 60.,
                                line.text
                            );
                            if Some(i) == active {
                                ui.strong(label);
                            } else {
                                ui.label(label);
                            }
                            if ui
                                .add(
                                    egui::TextEdit::multiline(&mut row.text)
                                        .desired_rows(1)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                self.changed = Some(Instant::now());
                            }
                        }
                    });
            });
    }

    fn save(&mut self, force: bool) -> io::Result<bool> {
        if !self
            .changed
            .is_some_and(|t| force || t.elapsed() >= Duration::from_millis(500))
        {
            return Ok(false);
        }
        if std::fs::read_to_string(&self.path)? != self.source {
            return Err(io::Error::other("文件已在外部改动"));
        }
        // Rows are shown in time order, but edits must follow file order.
        let mut order: Vec<_> = (0..self.rows.len()).collect();
        order.sort_unstable_by_key(|&i| self.rows[i].range.start);
        let mut output = String::with_capacity(self.source.len());
        let mut ranges = Vec::with_capacity(self.rows.len());
        let mut offset = 0;
        for i in order {
            let Translation { range, text } = &self.rows[i];
            output.push_str(&self.source[offset..range.start]);
            let start = output.len();
            if self.lyrics.lines[i]
                .translation
                .as_deref()
                .unwrap_or_default()
                == text
            {
                // Preserve entity spelling, whitespace and line endings byte-for-byte.
                output.push_str(&self.source[range.clone()]);
            } else {
                output.push_str(&partial_escape(text.replace("\r\n", "\n")));
            }
            ranges.push((i, start..output.len()));
            offset = range.end;
        }
        output.push_str(&self.source[offset..]);
        if output == self.source {
            self.changed = None;
            return Ok(false);
        }
        let temp = self
            .path
            .with_extension(format!("ttml.{}.tmp", std::process::id()));
        std::fs::write(&temp, &output)?;
        std::fs::rename(&temp, &self.path)?;
        self.source = output;
        for (i, range) in ranges {
            self.rows[i].range = range;
            self.lyrics.lines[i].translation = Some(self.rows[i].text.clone());
        }
        self.changed = None;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_external_change_keeps_unsaved_text_when_switching_tracks() {
        let audio =
            std::env::temp_dir().join(format!("arualis-conflict-{}.wav", std::process::id()));
        let path = audio.with_extension("ttml");
        let source = r#"<p begin="1s">声<span ttm:role="x-translation">旧</span></p>"#;
        std::fs::write(&path, source).unwrap();
        let mut session = EditorSession::new(true);
        session.update(Some(&audio)).unwrap();
        let editor = session.editor.as_mut().unwrap();
        editor.rows[0].text = "未保存".into();
        editor.changed = Some(Instant::now());
        std::fs::write(&path, "外部改动").unwrap();
        assert!(session.update(None).is_err());
        assert_eq!(session.editor.as_ref().unwrap().rows[0].text, "未保存");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "外部改动");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn flush_edits_without_changing_timed_words() {
        let path =
            std::env::temp_dir().join(format!("arualis-lyric-editor-{}.ttml", std::process::id()));
        let original = r#"<p begin="1s" end="3s"><span begin="1s" end="3s">声</span><span ttm:role="x-translation">旧译</span></p>"#;
        std::fs::write(&path, original).unwrap();
        let mut editor = LyricEditor::load(path.clone()).unwrap().unwrap();
        editor.rows[0].text = "声音 <远方>".into();
        editor.changed = Some(Instant::now());
        assert!(editor.save(true).unwrap());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            original.replace("旧译", "声音 &lt;远方&gt;")
        );
        assert!(!editor.save(true).unwrap());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn unsorted_ttml_preserves_untouched_paragraph() {
        let path = std::env::temp_dir().join(format!(
            "arualis-review-unsorted-{}.ttml",
            std::process::id()
        ));
        let orig = concat!(
            r#"<p begin="10s" end="11s"><span begin="10s" end="11s">ten</span><span ttm:role="x-translation">十</span></p>"#,
            r#"<p begin="5s" end="6s"><span begin="5s" end="6s">five</span><span ttm:role="x-translation">五</span></p>"#
        );
        std::fs::write(&path, orig).unwrap();
        let mut editor = LyricEditor::load(path.clone()).unwrap().unwrap();
        let i = editor
            .lyrics
            .lines
            .iter()
            .position(|l| l.text == "five")
            .unwrap();
        editor.rows[i].text = "第五".to_owned();
        editor.changed = Some(Instant::now());
        editor.save(true).unwrap();
        let saved = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(saved, orig.replace("五", "第五"));
    }

    #[test]
    fn repeated_edits_keep_source_ranges_and_entity_spelling() {
        let path =
            std::env::temp_dir().join(format!("arualis-ttml-ranges-{}.ttml", std::process::id()));
        let original = concat!(
            "\u{feff}<tt><body>\r\n",
            r#"<p begin="7s"><span>third</span><span ttm:role="x-translation">丙</span></p>"#,
            r#"<p begin="1s"><span>first</span><span xml:lang="zh" ttm:role="x-translation">  &#x7532; &amp;lt;  </span></p>"#,
            r#"<p begin="4s"><span>second</span><span ttm:role="x-translation">乙</span></p>"#,
            "\r\n</body></tt>"
        );
        std::fs::write(&path, original).unwrap();
        let mut editor = LyricEditor::load(path.clone()).unwrap().unwrap();
        assert_eq!(editor.rows[0].text, "甲 &lt;");
        editor.rows[2].text = "丙 & <三>".into();
        editor.changed = Some(Instant::now());
        assert!(editor.save(true).unwrap());
        editor.rows[1].text.clear();
        editor.changed = Some(Instant::now());
        assert!(editor.save(true).unwrap());
        let expected = original
            .replace('丙', "丙 &amp; &lt;三&gt;")
            .replace('乙', "");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
        let reopened = LyricEditor::load(path.clone()).unwrap().unwrap();
        assert_eq!(reopened.rows[1].text, "");
        assert_eq!(reopened.rows[2].text, "丙 & <三>");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn ambiguous_or_nested_translations_are_read_only() {
        for span in [
            r#"<span ttm:role="x-translation">甲</span><span ttm:role="x-translation">乙</span>"#,
            r#"<span ttm:role="x-translation"><span>甲</span></span>"#,
            r#"<span><span ttm:role="x-translation">乙</span></span>"#,
            r#"<span ttm:role="x-translation"/>"#,
            r#"<span ttm:role="x-translation">甲"#,
        ] {
            let source = format!(r#"<p begin="1s"><span>first</span>{span}</p>"#);
            assert!(editable_ttml(&source).is_none(), "{span}");
        }
    }
}
