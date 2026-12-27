//! Artwork belongs to the track. Only an idle dock shows the brand mark.
use egui::{Color32, Context, CornerRadius, Rect, TextureHandle, Ui};

use super::{ease_out_cubic, NowPlaying};
use crate::render::logo::{LogoFrame, LogoSlot};
use crate::streaming::StreamingSnapshot;

#[derive(Default)]
enum Artwork {
    #[default]
    Idle,
    Missing,
    Album {
        hash: u64,
        texture: TextureHandle,
    },
}

#[derive(Default)]
pub(super) struct Cover {
    current: Artwork,
    outgoing: Option<Artwork>,
    loaded: Option<(bool, u64)>,
    gap: f32,
    progress: f32,
}

#[derive(Clone, Copy)]
pub(super) enum Placement {
    Dock,
    Showcase,
}

impl Cover {
    pub fn has_album(&self) -> bool {
        matches!(self.current, Artwork::Album { .. })
    }

    pub fn update(&mut self, ctx: &Context, track: &NowPlaying<'_>, dt: f32) -> bool {
        // A pause keeps the selected album. A player can also be running
        // before it supplies the title of the first track.
        let occupied = track.has_track || track.playing;
        self.sync(ctx, track.snapshot, track.streaming, occupied, dt)
    }

    fn sync(
        &mut self,
        ctx: &Context,
        snap: &StreamingSnapshot,
        streaming: bool,
        occupied: bool,
        dt: f32,
    ) -> bool {
        let dt = dt.clamp(0., 0.05);
        if self.outgoing.is_some() {
            self.progress = (self.progress + dt / 0.48).min(1.);
            if self.progress >= 1. {
                self.outgoing = None;
            }
        }

        let next = if let Some((w, h, pixels)) =
            snap.atmosphere.thumb_rgba.as_ref().filter(|_| occupied)
        {
            self.gap = 0.;
            let key = (streaming, snap.atmosphere_version);
            if self.loaded == Some(key) {
                return false;
            }
            self.loaded = Some(key);
            let hash = hash_cover_rgba(*w, *h, pixels);
            if matches!(self.current, Artwork::Album { hash: old, .. } if old == hash) {
                return false;
            }
            let image = egui::ColorImage::from_rgba_unmultiplied([*w, *h], pixels);
            let texture = ctx.load_texture(
                format!("album_cover_{hash}"),
                image,
                egui::TextureOptions::LINEAR,
            );
            Artwork::Album { hash, texture }
        } else {
            if matches!(
                (&self.current, occupied),
                (Artwork::Idle, false) | (Artwork::Missing, true)
            ) {
                self.gap = 0.;
                return false;
            }
            // A player can publish the title and art one MPRIS poll apart.
            // Bridge that gap so two covers dissolve directly into each other.
            self.gap += dt;
            if self.gap < 0.25 {
                return false;
            }
            self.gap = 0.;
            self.loaded = None;
            if occupied {
                Artwork::Missing
            } else {
                Artwork::Idle
            }
        };

        let changed_album = self.has_album() && matches!(next, Artwork::Album { .. });
        self.outgoing = Some(std::mem::replace(&mut self.current, next));
        self.progress = 0.;
        changed_album
    }

    pub fn paint(&self, ui: &Ui, rect: Rect, radius: u8, placement: Placement, alpha: f32) {
        let large = matches!(placement, Placement::Showcase);
        let paint = |art: &Artwork, rect: Rect, opacity: f32| {
            let opacity = alpha * opacity;
            if opacity <= 0.001 {
                return;
            }
            let corners = CornerRadius::same(radius);
            match art {
                Artwork::Idle => {
                    if !large {
                        LogoFrame::default().paint(ui, rect, LogoSlot::Dock, opacity);
                    }
                }
                Artwork::Album { texture, .. } => {
                    egui::Image::new(texture)
                        .corner_radius(corners)
                        .tint(Color32::from_white_alpha((opacity * 255.) as u8))
                        .paint_at(ui, rect);
                }
                Artwork::Missing => {
                    let p = ui.painter();
                    p.rect_filled(
                        rect,
                        corners,
                        Color32::from_white_alpha((opacity * 16.) as u8),
                    );
                    p.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "♪",
                        egui::FontId::proportional(rect.width() * if large { 0.28 } else { 0.4 }),
                        Color32::from_white_alpha((opacity * 154.) as u8),
                    );
                }
            }
        };
        if let Some(prev) = &self.outgoing {
            let t = ease_out_cubic(self.progress);
            let shrink = (t * if large { 6. } else { 2. }).round();
            let offset = ((1. - t) * if large { 5. } else { 2. }).round();
            paint(prev, rect.shrink(shrink), 1. - t);
            paint(&self.current, rect.translate(egui::vec2(0., offset)), t);
        } else {
            paint(&self.current, rect, 1.);
        }
    }
}

/// Sample the cover to avoid replaying the transition on same-album track changes.
fn hash_cover_rgba(w: usize, h: usize, rgba: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for v in [w as u64, h as u64, rgba.len() as u64] {
        hash ^= v;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let step = (rgba.len() / 2048) | 1;
    let mut i = 0usize;
    while i < rgba.len() {
        hash ^= rgba[i] as u64;
        hash = hash.wrapping_mul(0x100000001b3);
        i += step;
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn album(version: u64, blue: u8) -> StreamingSnapshot {
        let mut snap = StreamingSnapshot::default();
        snap.atmosphere_version = version;
        snap.atmosphere.thumb_rgba = Some((1, 1, std::sync::Arc::new(vec![0, 0, blue, 255])));
        snap
    }

    #[test]
    fn an_idle_mark_gives_way_to_artwork_and_returns_only_when_empty() {
        let ctx = Context::default();
        let mut cover = Cover::default();
        let track = album(1, 200);
        assert!(matches!(cover.current, Artwork::Idle));
        assert!(!cover.sync(&ctx, &track, true, true, 0.05));
        assert!(cover.has_album());
        assert!(matches!(cover.outgoing, Some(Artwork::Idle)));
        for _ in 0..12 {
            cover.sync(&ctx, &track, true, true, 0.05);
        }
        assert!(cover.outgoing.is_none());
        // Stopped players can still publish the last cover.
        for _ in 0..6 {
            cover.sync(&ctx, &track, true, false, 0.05);
        }
        assert!(matches!(cover.current, Artwork::Idle));
        cover.sync(&ctx, &track, true, true, 0.05);
        assert!(cover.has_album());
    }

    #[test]
    fn transient_metadata_gaps_never_insert_a_mark_between_albums() {
        let ctx = Context::default();
        let mut cover = Cover::default();
        let gap = StreamingSnapshot::default();
        cover.sync(&ctx, &album(1, 50), true, true, 0.05);
        for occupied in [false, true, true, true] {
            cover.sync(&ctx, &gap, true, occupied, 0.05);
            assert!(cover.has_album());
        }
        assert!(cover.sync(&ctx, &album(2, 200), true, true, 0.05));
        assert!(matches!(cover.outgoing, Some(Artwork::Album { .. })));
        assert!(!cover.sync(&ctx, &album(3, 200), true, true, 0.05));
        assert!(cover.sync(&ctx, &album(3, 50), false, true, 0.05));
    }

    #[test]
    fn a_song_without_art_uses_a_note_even_when_art_arrives_late() {
        let ctx = Context::default();
        let mut cover = Cover::default();
        let empty = StreamingSnapshot::default();
        for _ in 0..20 {
            cover.sync(&ctx, &empty, false, true, 0.05);
        }
        assert!(matches!(cover.current, Artwork::Missing));
        assert!(cover.outgoing.is_none());
        cover.sync(&ctx, &album(1, 200), false, true, 0.05);
        assert!(cover.has_album());
        assert!(matches!(cover.outgoing, Some(Artwork::Missing)));
    }
}
