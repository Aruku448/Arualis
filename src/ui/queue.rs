//! Queue controls stay visible while the fixed-height track rows scroll.
use egui::{Align2, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Ui, Vec2};

use super::HudState;
use crate::audio::{AudioEngine, PlaybackSnapshot};
use crate::streaming::StreamingHub;

const ROW_HEIGHT: f32 = 34.0;

pub(super) enum Action {
    Import,
    Clear,
    Select(usize),
    #[cfg(target_os = "android")]
    Scan,
}

impl Action {
    pub fn apply(self, hud: &mut HudState, audio: &AudioEngine, streaming: &mut StreamingHub) {
        match self {
            Self::Import => {
                #[cfg(target_os = "android")]
                crate::android_bridge::request_open_audio_files();
                #[cfg(not(target_os = "android"))]
                if let Some(paths) = rfd::FileDialog::new()
                    .add_filter("Audio", &["mp3", "flac", "wav", "ogg", "m4a", "aac"])
                    .pick_files()
                    .filter(|paths| !paths.is_empty())
                {
                    streaming.disable_loopback();
                    audio.enqueue_files(paths);
                }
            }
            Self::Clear => {
                audio.clear_playlist();
                hud.status_toast = Some("已清空本地播放队列".into());
            }
            Self::Select(index) => {
                streaming.disable_loopback();
                audio.select_track(index);
            }
            #[cfg(target_os = "android")]
            Self::Scan => crate::android_bridge::request_scan_local_music(),
        }
    }
}

pub(super) fn draw(
    ui: &mut Ui,
    playback: &PlaybackSnapshot,
    streaming: bool,
    sample_rate: f32,
    accent: Color32,
) -> Option<Action> {
    let titles = &playback.titles;
    let action = header(ui, streaming, sample_rate, titles.len());
    ui.add_space(10.0);
    if titles.is_empty() {
        return action.or(empty_queue(ui));
    }

    let selected = (!streaming).then_some(playback.current_track);
    action.or(rows(ui, titles, selected, accent))
}

fn rows(
    ui: &mut Ui,
    titles: &[String],
    selected: Option<usize>,
    accent: Color32,
) -> Option<Action> {
    egui::ScrollArea::vertical()
        .id_salt("queue_rows")
        .min_scrolled_height(ROW_HEIGHT)
        .auto_shrink([false, false])
        .show_rows(ui, ROW_HEIGHT, titles.len(), |ui, visible| {
            let mut clicked = None;
            for index in visible {
                if row(ui, &titles[index], selected == Some(index), accent).clicked() {
                    clicked = Some(Action::Select(index));
                }
            }
            clicked
        })
        .inner
}

fn header(ui: &mut Ui, streaming: bool, sample_rate: f32, count: usize) -> Option<Action> {
    let mut action = None;
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(108, 116, 136, 22))
        .corner_radius(20)
        .inner_margin(egui::Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let reserve = if count == 0 { 84.0 } else { 126.0 };
                let info_width = (ui.available_width() - reserve).max(60.0);
                ui.vertical(|ui| {
                    ui.set_width(info_width);
                    let source = if streaming {
                        "流媒体实时监听"
                    } else {
                        "本地无损引擎"
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(source)
                                .size(13.0)
                                .strong()
                                .color(Color32::from_rgb(248, 250, 255)),
                        )
                        .truncate(),
                    );
                    let summary = format!("{:.1} kHz · {} 首本地曲目", sample_rate / 1000.0, count);
                    ui.add(
                        egui::Label::new(
                            RichText::new(summary)
                                .size(11.0)
                                .color(Color32::from_rgba_unmultiplied(190, 200, 220, 205)),
                        )
                        .truncate(),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(primary_button("+ 导入音频")).clicked() {
                        action = Some(Action::Import);
                    }
                    if count > 0
                        && ui
                            .add(
                                egui::Button::new(
                                    RichText::new("清空")
                                        .size(11.0)
                                        .color(Color32::from_rgba_unmultiplied(210, 218, 232, 215)),
                                )
                                .fill(Color32::from_rgba_unmultiplied(112, 120, 140, 36))
                                .stroke(egui::Stroke::NONE)
                                .corner_radius(13),
                            )
                            .clicked()
                    {
                        action = Some(Action::Clear);
                    }
                });
            });
        });
    action
}

fn primary_button(label: &str) -> egui::Button<'_> {
    egui::Button::new(
        RichText::new(label)
            .size(11.5)
            .strong()
            .color(Color32::from_rgb(12, 14, 20)),
    )
    .fill(Color32::from_rgba_unmultiplied(242, 246, 255, 238))
    .stroke(egui::Stroke::NONE)
    .corner_radius(13)
}

fn empty_queue(ui: &mut Ui) -> Option<Action> {
    egui::ScrollArea::vertical()
        .id_salt("queue_empty")
        .show(ui, |ui| {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                #[cfg(target_os = "android")]
                let hint =
                    "点击上方「+ 导入音频」选择本地无损音乐\n或开启系统内录联动正在播放的音乐 App";
                #[cfg(not(target_os = "android"))]
                let hint = "拖入 FLAC / WAV / MP3 到窗口\n或点击上方「+ 导入音频」";
                ui.label(
                    RichText::new(hint)
                        .size(12.0)
                        .color(Color32::from_rgba_unmultiplied(185, 195, 212, 135)),
                );
                #[cfg(target_os = "android")]
                {
                    ui.add_space(10.0);
                    if ui
                        .add(primary_button("扫描本机音乐库（一键导入）"))
                        .clicked()
                    {
                        return Some(Action::Scan);
                    }
                }
                None
            })
            .inner
        })
        .inner
}

fn row(ui: &mut Ui, title: &str, selected: bool, accent: Color32) -> egui::Response {
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), ROW_HEIGHT), Sense::click());
    let painter = ui.painter().with_clip_rect(rect);
    let bg = if selected {
        accent.gamma_multiply(0.22)
    } else if response.hovered() {
        Color32::from_white_alpha(18)
    } else {
        Color32::TRANSPARENT
    };
    painter.rect_filled(rect, CornerRadius::same(9), bg);
    if selected {
        let bar = Rect::from_min_size(
            Pos2::new(rect.left() + 4.0, rect.top() + 8.0),
            Vec2::new(2.5, rect.height() - 16.0),
        );
        painter.rect_filled(bar, CornerRadius::same(2), accent);
    }
    let ink = if selected {
        Color32::from_rgba_unmultiplied(250, 252, 255, 250)
    } else {
        Color32::from_rgba_unmultiplied(215, 222, 236, 195)
    };
    painter.text(
        Pos2::new(rect.left() + 14.0, rect.center().y),
        Align2::LEFT_CENTER,
        title,
        egui::FontId::proportional(12.0),
        ink,
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, Id, PointerButton, RawInput};

    #[test]
    fn scrolled_queue_paints_only_visible_titles_and_selects_absolute_index() {
        let ctx = Context::default();
        let titles: Vec<_> = (0..10_000).map(|i| format!("Track {i}")).collect();
        let frame = |events| {
            let mut action = None;
            let output = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(320., 180.))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let mut state = egui::scroll_area::State::default();
                        state.offset.y = 5000. * (ROW_HEIGHT + ui.spacing().item_spacing.y);
                        state.store(ctx, ui.make_persistent_id(Id::new("queue_rows")));
                        action = rows(ui, &titles, None, Color32::WHITE);
                    });
                },
            );
            (output, action)
        };
        let (output, _) = frame(vec![]);
        let labels: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(label) => Some(label),
                _ => None,
            })
            .collect();
        assert!((2..=8).contains(&labels.len()));
        assert_eq!(labels[1].galley.text(), "Track 5001");
        let pos = labels[1].pos + Vec2::splat(4.);
        let button = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        let (_, action) = frame(vec![Event::PointerMoved(pos), button(true), button(false)]);
        assert!(matches!(action, Some(Action::Select(5001))));
    }
}
