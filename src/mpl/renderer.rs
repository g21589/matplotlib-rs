//! Port of the Python half of `matplotlib.backends.backend_agg.RendererAgg`
//! (text drawing, metrics) on top of the Rust Agg renderer.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Weak};

use super::artist::GcState;
use super::fonts::{resolve_font, FontProperties, ResolvedFont};
use super::path::Path;
use super::transforms::{Mat, PyRadians};
use crate::agg::pixfmt::Rgba;
use crate::agg::TransAffine;
use crate::backend::renderer_agg::{Dashes, RendererAgg};
use crate::font::outline::FtMatrix;
use crate::font::{face, FontData, FtFont, GlyphBitmap};

#[derive(Clone, PartialEq, Eq, Hash)]
struct MetricsKey {
    text: String,
    prop: FontProperties,
    ismath: bool,
    dpi: u64,
    hinting: String,
}

impl MetricsKey {
    fn new(s: &str, prop: &FontProperties, ismath: bool, dpi: f64) -> Self {
        Self {
            text: s.to_string(),
            prop: prop.clone(),
            ismath,
            dpi: dpi.to_bits(),
            hinting: super::rc::rc().string("text.hinting"),
        }
    }
}

struct Metrics {
    size: (f64, f64, f64),
    // The very same shaping pass supplies both the advance and the glyphs.
    // Metrics must not keep evicted font files alive.
    shaped: Option<(Weak<ResolvedFont>, Arc<[GlyphDraw]>)>,
}

#[derive(Default)]
struct TextCache {
    metrics: HashMap<MetricsKey, Metrics>,
    glyph_count: usize,
    sized_font: Option<(Arc<ResolvedFont>, f64, f64)>,
    bounds: face::GlyphBounds,
}

// Keep an entire 5,400-label grouped plot while bounding changing labels.
const MAX_TEXT_METRICS: usize = 8192;

impl TextCache {
    fn measure(&mut self, s: &str, prop: &FontProperties, dpi: f64) -> Metrics {
        let Some(font) = resolve_font(prop) else {
            return Metrics { size: (0.0, 0.0, 0.0), shaped: None };
        };
        if !matches!(&self.sized_font, Some((f, size, d)) if Arc::ptr_eq(f, &font) && *size == prop.size && *d == dpi) {
            self.bounds.clear();
            self.sized_font = Some((font.clone(), prop.size, dpi));
        }
        let fts = font.ft_fonts(prop.size, dpi);
        let refs: Vec<_> = fts.iter().collect();
        let warn: Vec<_> = (0..fts.len()).map(|i| Some(i) == font.last_resort).collect();
        let cps: Vec<_> = s.chars().map(|c| c as u32).collect();
        let (glyphs, used) = face::layout_with_fallbacks_used(&refs, &cps);
        let (adv, bbox, missing, seen) = face::measure_layout(&refs, &cps, &warn, &glyphs, used, &mut self.bounds);
        note_missing_glyphs(&missing, &seen, &fts);
        let size = (adv as f64 / 64.0, (bbox.y_max - bbox.y_min) as f64 / 64.0, (-bbox.y_min) as f64 / 64.0);
        // Bound the additional memory retained by a long-lived renderer.
        let shaped = (self.glyph_count + glyphs.len() <= 131072).then(|| {
            self.glyph_count += glyphs.len();
            (Arc::downgrade(&font), draw_glyphs(&glyphs, prop.size).into())
        });
        Metrics { size, shaped }
    }
}

fn draw_glyphs(glyphs: &[(usize, face::ShapedGlyph)], size: f64) -> Vec<GlyphDraw> {
    face::positioned_glyphs(glyphs)
        .map(|(font, gid, dx, dy)| GlyphDraw { font, size, gid, slant: 0.0, extend: 1.0, dx, dy })
        .collect()
}

/// A renderer implemented outside the Rust core (matplotlib's vector
/// backends): drawing calls, text metrics and groups are forwarded to it.
pub trait ForeignRenderer: Send + Sync {
    fn draw_path(&self, gc: &GcState, path: &Path, trans: &Mat, face: Option<Rgba>);
    fn draw_markers(&self, gc: &GcState, marker: &Path, marker_trans: &Mat, path: &Path, trans: &Mat, face: Option<Rgba>);
    #[allow(clippy::too_many_arguments)]
    fn draw_path_collection(
        &self,
        gc: &GcState,
        master_transform: &Mat,
        paths: &[Path],
        transforms: &[Mat],
        offsets: &[[f64; 2]],
        offset_trans: &Mat,
        facecolors: &[Rgba],
        edgecolors: &[Rgba],
        linewidths: &[f64],
        linestyles: &[(f64, Option<Vec<f64>>)],
        antialiaseds: &[bool],
    );
    fn draw_image(&self, gc: &GcState, x: f64, y: f64, rgba: &[u8], w: usize, h: usize);
    #[allow(clippy::too_many_arguments)]
    fn draw_text(&self, gc: &GcState, x: f64, y: f64, s: &str, prop: &FontProperties, angle: f64, ismath: bool, mtext: Option<&MText<'_>>);
    fn text_metrics(&self, s: &str, prop: &FontProperties, ismath: bool) -> (f64, f64, f64);
    fn open_group(&self, name: &str, gid: Option<&str>);
    fn close_group(&self, name: &str);
    /// What matplotlib's `allow_rasterization` does before drawing a
    /// non-rasterized artist (stop a pending rasterization).
    fn artist_start(&self);
    /// What `allow_rasterization` does around the draw of a rasterized
    /// group (`Axes.set_rasterization_zorder`); returns the figure dpi
    /// while rasterizing.
    fn raster_begin(&self) -> Option<f64>;
    fn raster_end(&self);
    /// `flipy()` and the canvas height (for text positions).
    fn flipy(&self) -> bool;
    fn canvas_height(&self) -> f64;
    fn as_any(&self) -> &dyn std::any::Any;
}

/// The `mtext` argument of `draw_text`: the text's mirrored object, if
/// any, and what renderers use of it (anchor in display space, alignment).
pub struct MText<'a> {
    pub owner: Option<&'a OwnerRef>,
    pub x: f64,
    pub y: f64,
    pub ha: &'a str,
    pub va: &'a str,
    pub rotation_mode: &'a str,
}

/// The object an artist mirrors (e.g. the Python `Text` passed as `mtext`).
#[derive(Clone)]
pub struct OwnerRef(pub Arc<dyn std::any::Any + Send + Sync>);

impl std::fmt::Debug for OwnerRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OwnerRef")
    }
}

thread_local! {
    static FOREIGN: RefCell<Vec<Arc<dyn ForeignRenderer>>> = const { RefCell::new(Vec::new()) };
}

/// Make *f* the renderer whose metrics layout uses until [`pop_foreign`].
pub fn push_foreign(f: Arc<dyn ForeignRenderer>) {
    FOREIGN.with(|s| s.borrow_mut().push(f));
}

pub fn pop_foreign() {
    FOREIGN.with(|s| {
        s.borrow_mut().pop();
    });
}

fn current_foreign() -> Option<Arc<dyn ForeignRenderer>> {
    FOREIGN.with(|s| s.borrow().last().cloned())
}

/// Consecutive tick labels often share glyphs even when every string
/// differs. Integer pixel translations only move the bitmap. Keep the
/// exact 26.6 subpixel offsets, including for negative and rotated text.
#[derive(Default)]
struct GlyphCache {
    font: Option<Arc<FontData>>,
    style: Option<(crate::font::face::SizeMetrics, FtMatrix, bool)>,
    images: HashMap<(u32, u8, u8), GlyphBitmap>,
    bytes: usize,
}

impl GlyphCache {
    fn rasterize(font: &FtFont, gid: u32, aa: bool) -> Option<GlyphBitmap> {
        let mut bm = font.render_glyph(gid).ok()?;
        if !aa {
            for v in &mut bm.buffer {
                *v = if *v >= 128 { 255 } else { 0 };
            }
        }
        Some(bm)
    }

    fn bitmap(&mut self, font: &FtFont, gid: u32, aa: bool) -> Option<(&GlyphBitmap, i32, i32)> {
        let style = (font.size, font.matrix, aa);
        let (x, y) = font.delta;
        let key = (gid, (x & 63) as u8, (y & 63) as u8);
        if self.style != Some(style) || !self.font.as_ref().is_some_and(|f| Arc::ptr_eq(f, &font.data))
            || self.bytes >= 4 * 1024 * 1024 || self.images.len() >= 8192
        {
            self.images.clear();
            self.bytes = 0;
            self.font = Some(font.data.clone());
            self.style = Some(style);
        }
        let dx = (x >> 6) as i32;
        let dy = (y >> 6) as i32;
        let bm = match self.images.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let mut bm = Self::rasterize(font, gid, aa)?;
                bm.left -= dx;
                bm.top -= dy;
                self.bytes += bm.buffer.len();
                e.insert(bm)
            }
        };
        Some((bm, bm.left + dx, bm.top + dy))
    }
}

pub struct Renderer {
    pub agg: RendererAgg,
    /// drawing and text metrics go to this renderer instead of `agg`
    pub foreign: Option<Arc<dyn ForeignRenderer>>,
    /// float canvas size (`RendererAgg.width/height` in Python)
    pub width: f64,
    pub height: f64,
    pub dpi: f64,
    text: TextCache,
    glyphs: GlyphCache,
    /// drawing calls are ignored (`_draw_disabled`)
    pub disabled: bool,
    /// rendered glyph bitmaps at angle 0, by (font, size, dpi, glyph,
    /// sub-pixel offset in 1/64 px, antialiased); the bitmap is stored
    /// for the fractional offset only and replayed at whole-pixel shifts
    glyph_cache: HashMap<GlyphKey, Arc<CachedGlyph>, super::FastBuildHasher>,
    /// shaped glyphs of a text, by (text, font properties, dpi, rc version)
    shape_cache: HashMap<ShapeKey, (Arc<ResolvedFont>, Arc<Vec<GlyphDraw>>), super::FastBuildHasher>,
}

type GlyphKey = (usize, u64, u64, u32, i64, i64, bool);
type ShapeKey = (String, FontProperties, u64, u64);

/// A glyph bitmap with its non-zero cover runs, (row, x0, x1).
struct CachedGlyph {
    bm: crate::font::GlyphBitmap,
    spans: Vec<(i32, i32, i32)>,
}

impl CachedGlyph {
    fn new(bm: crate::font::GlyphBitmap) -> CachedGlyph {
        let w = bm.width as usize;
        let mut spans = Vec::new();
        if w > 0 {
            for row in 0..bm.rows as usize {
                let line = &bm.buffer[row * w..(row + 1) * w];
                let mut x = 0;
                while x < w {
                    if line[x] == 0 {
                        x += 1;
                        continue;
                    }
                    let x0 = x;
                    while x < w && line[x] != 0 {
                        x += 1;
                    }
                    spans.push((row as i32, x0 as i32, x as i32));
                }
            }
        }
        CachedGlyph { bm, spans }
    }
}

/// `np.round(v).astype(int)` / Python `round()`.
#[inline]
pub fn py_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

impl Renderer {
    pub fn new(width: f64, height: f64, dpi: f64) -> Renderer {
        Renderer {
            agg: RendererAgg::new(width as u32, height as u32, dpi),
            foreign: None,
            width,
            height,
            dpi,
            text: TextCache::default(),
            glyphs: GlyphCache::default(),
            disabled: false,
            glyph_cache: HashMap::default(),
            shape_cache: HashMap::default(),
        }
    }

    /// A renderer used only for text metrics (no pixel buffer); the metrics
    /// are those of the current foreign renderer, if any.
    pub fn metrics_only(width: f64, height: f64, dpi: f64) -> Renderer {
        Renderer {
            agg: RendererAgg::new(1, 1, dpi),
            foreign: current_foreign(),
            width,
            height,
            dpi,
            text: TextCache::default(),
            glyphs: GlyphCache::default(),
            disabled: true,
            glyph_cache: HashMap::default(),
            shape_cache: HashMap::default(),
        }
    }

    /// A renderer forwarding everything to *f*.
    pub fn foreign(f: Arc<dyn ForeignRenderer>, width: f64, height: f64, dpi: f64) -> Renderer {
        Renderer {
            agg: RendererAgg::new(1, 1, dpi),
            foreign: Some(f),
            width,
            height,
            dpi,
            text: TextCache::default(),
            glyphs: GlyphCache::default(),
            disabled: false,
            glyph_cache: HashMap::default(),
            shape_cache: HashMap::default(),
        }
    }

    /// `open_group` (a no-op for Agg).
    pub fn open_group(&mut self, name: &str, gid: Option<&str>) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.open_group(name, gid);
        }
    }

    /// Called when a (non-rasterized) artist starts drawing.
    pub fn artist_start(&mut self) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.artist_start();
        }
    }

    /// Start a rasterized group (a no-op for Agg); returns the figure dpi
    /// to draw it at.
    pub fn raster_begin(&mut self) -> Option<f64> {
        match (self.disabled, &self.foreign) {
            (false, Some(f)) => f.raster_begin(),
            _ => None,
        }
    }

    pub fn raster_end(&mut self) {
        if let (false, Some(f)) = (self.disabled, &self.foreign) {
            f.raster_end();
        }
    }

    pub fn close_group(&mut self, name: &str) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.close_group(name);
        }
    }

    /// `flipy()` and `get_canvas_width_height()[1]`, for text positions.
    pub fn text_flip(&self) -> Option<f64> {
        match &self.foreign {
            Some(f) => f.flipy().then(|| f.canvas_height()),
            None => Some(self.height),
        }
    }

    pub fn points_to_pixels(&self, points: f64) -> f64 {
        points * self.dpi / 72.0
    }

    pub fn clear(&mut self) {
        self.agg.clear();
    }

    pub fn draw_path(&mut self, gc: &GcState, path: &Path, trans: &Mat, face: Option<Rgba>) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.draw_path(gc, path, trans, face);
            return;
        }
        let g = gc.to_agg();
        let face = gc.face(face, false);
        self.agg.draw_path(&g, path, &TransAffine::from_matrix(trans), face);
    }

    pub fn draw_markers(&mut self, gc: &GcState, marker: &Path, marker_trans: &Mat, path: &Path, trans: &Mat, face: Option<Rgba>) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.draw_markers(gc, marker, marker_trans, path, trans, face);
            return;
        }
        let g = gc.to_agg();
        let face = gc.face(face, false);
        self.agg.draw_markers(
            &g,
            marker,
            &TransAffine::from_matrix(marker_trans),
            path,
            &TransAffine::from_matrix(trans),
            face,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_path_collection(
        &mut self,
        gc: &GcState,
        master_transform: &Mat,
        paths: &[Path],
        transforms: &[Mat],
        offsets: &[[f64; 2]],
        offset_trans: &Mat,
        facecolors: &[Rgba],
        edgecolors: &[Rgba],
        linewidths: &[f64],
        linestyles: &[(f64, Option<Vec<f64>>)],
        antialiaseds: &[bool],
    ) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.draw_path_collection(
                gc,
                master_transform,
                paths,
                transforms,
                offsets,
                offset_trans,
                facecolors,
                edgecolors,
                linewidths,
                linestyles,
                antialiaseds,
            );
            return;
        }
        let g = gc.to_agg();
        let trs: Vec<TransAffine> = transforms.iter().map(TransAffine::from_matrix).collect();
        let ls: Vec<Dashes> = linestyles
            .iter()
            .map(|(o, d)| match d {
                Some(seq) if !seq.is_empty() => Dashes::from_seq(*o, seq),
                _ => Dashes::default(),
            })
            .collect();
        let has_codes = paths.iter().any(|p| p.codes.is_some());
        self.agg.draw_path_collection(
            &g,
            &TransAffine::from_matrix(master_transform),
            paths,
            &trs,
            offsets,
            &TransAffine::from_matrix(offset_trans),
            facecolors,
            edgecolors,
            linewidths,
            &ls,
            antialiaseds,
            true,
            has_codes,
            &[],
        );
    }

    pub fn draw_image(&mut self, gc: &GcState, x: f64, y: f64, rgba: &[u8], w: usize, h: usize) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.draw_image(gc, x, y, rgba, w, h);
            return;
        }
        let g = gc.to_agg();
        self.agg.draw_image(&g, x, y, rgba, w, h);
    }

    /// `get_text_width_height_descent` (cached like `_get_text_metrics_with_cache`).
    pub fn get_text_width_height_descent(&mut self, s: &str, prop: &FontProperties, ismath: bool) -> (f64, f64, f64) {
        let key = MetricsKey::new(s, prop, ismath, self.dpi);
        if let Some(v) = self.text.metrics.get(&key) {
            return v.size;
        }
        // Reset the shaping budget before measuring the first new label.
        if self.text.metrics.len() >= MAX_TEXT_METRICS {
            self.text.metrics.clear();
            self.text.glyph_count = 0;
        }
        let metrics = match &self.foreign {
            Some(f) => Metrics { size: f.text_metrics(s, prop, ismath), shaped: None },
            None if ismath => Metrics { size: super::mathtext::mathtext_metrics(s, prop, self.dpi), shaped: None },
            None => self.text.measure(s, prop, self.dpi),
        };
        let size = metrics.size;
        self.text.metrics.insert(key, metrics);
        size
    }

    /// `draw_text` for plain (non-math) text.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(&mut self, gc: &GcState, x: f64, y: f64, s: &str, prop: &FontProperties, angle: f64, ismath: bool) {
        self.draw_text_for(gc, x, y, s, prop, angle, ismath, None);
    }

    /// `draw_text` with the `mtext` argument of matplotlib's renderers.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_for(&mut self, gc: &GcState, x: f64, y: f64, s: &str, prop: &FontProperties, angle: f64, ismath: bool, mtext: Option<&MText<'_>>) {
        if self.disabled {
            return;
        }
        if let Some(f) = &self.foreign {
            f.draw_text(gc, x, y, s, prop, angle, ismath, mtext);
            return;
        }
        if ismath {
            super::mathtext::draw_mathtext(self, gc, x, y, s, prop, angle);
            return;
        }
        // Shaping the same text with the same font is repeated every
        // redraw (tick labels); cache it on the renderer.
        let key: ShapeKey = (s.to_string(), prop.clone(), self.dpi.to_bits(), super::rc::rc_version());
        if let Some((font, glyphs)) = self.shape_cache.get(&key).cloned() {
            self.draw_text_glyphs_and_boxes(gc, x, y, angle, &font.fonts, &glyphs, &[]);
            return;
        }
        let Some(font) = resolve_font(prop) else { return };
        // Reuse the bounded metrics cache's shaped glyphs (0.1.0) when
        // present; otherwise shape once and populate the shape cache.
        let mkey = MetricsKey::new(s, prop, false, self.dpi);
        let cached = self.text.metrics.get(&mkey).and_then(|m| m.shaped.as_ref());
        let glyphs: Vec<GlyphDraw> = match cached {
            Some((f, glyphs)) if f.as_ptr() == Arc::as_ptr(&font) => glyphs.to_vec(),
            _ => {
                let fts = font.ft_fonts(prop.size, self.dpi);
                let refs: Vec<&FtFont> = fts.iter().collect();
                let cps: Vec<u32> = s.chars().map(|c| c as u32).collect();
                crate::font::face::layout_items_with_fallbacks(&refs, &cps)
                    .into_iter()
                    .map(|(f, gid, dx, dy)| GlyphDraw { font: f, size: prop.size, gid, slant: 0.0, extend: 1.0, dx, dy })
                    .collect()
            }
        };
        if self.shape_cache.len() > 32768 {
            self.shape_cache.clear();
        }
        self.shape_cache.insert(key, (font.clone(), Arc::new(glyphs.clone())));
        self.draw_text_glyphs_and_boxes(gc, x, y, angle, &font.fonts, &glyphs, &[]);
    }

    /// `_draw_text_glyphs_and_boxes`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_glyphs_and_boxes(
        &mut self,
        gc: &GcState,
        x: f64,
        y: f64,
        angle: f64,
        fonts: &[std::sync::Arc<crate::font::FontData>],
        glyphs: &[GlyphDraw],
        boxes: &[(f64, f64, f64, f64)],
    ) {
        let rad = angle.to_radians_py();
        let cos = rad.cos();
        let sin = rad.sin();
        let g = gc.to_agg();
        let height_i = self.height as i64;
        let mut ft: Option<(usize, FtFont)> = None;
        for gl in glyphs {
            // Angle-0 glyphs are stamps: the bitmap depends only on the
            // sub-pixel (1/64 px) part of the position, so cache it and
            // replay at whole-pixel offsets.
            if angle == 0.0 && gl.slant == 0.0 && gl.extend == 1.0 {
                let delta = (py_round(64.0 * (x + gl.dx)), py_round(64.0 * (self.height - y + gl.dy)));
                let frac = (delta.0.rem_euclid(64), delta.1.rem_euclid(64));
                let shift = (delta.0.div_euclid(64), delta.1.div_euclid(64));
                let key: GlyphKey = (
                    Arc::as_ptr(&fonts[gl.font]) as usize,
                    gl.size.to_bits(),
                    self.dpi.to_bits(),
                    gl.gid,
                    frac.0,
                    frac.1,
                    gc.antialiased,
                );
                let bm = match self.glyph_cache.get(&key) {
                    Some(bm) => bm.clone(),
                    None => {
                        let mut font = FtFont::new(fonts[gl.font].clone());
                        font.set_size(gl.size, self.dpi);
                        font.set_transform(FtMatrix::IDENTITY, frac);
                        let Ok(mut bm) = font.render_glyph(gl.gid) else { continue };
                        if !gc.antialiased {
                            for v in bm.buffer.iter_mut() {
                                *v = if *v >= 128 { 255 } else { 0 };
                            }
                        }
                        let bm = Arc::new(CachedGlyph::new(bm));
                        if self.glyph_cache.len() > 16384 {
                            self.glyph_cache.clear();
                        }
                        self.glyph_cache.insert(key, bm.clone());
                        bm
                    }
                };
                let left = bm.bm.left + shift.0 as i32;
                let top_row = height_i - (bm.bm.top as i64 + shift.1);
                let unclipped = g.cliprect.map(|c| c == [0.0; 4]).unwrap_or(true);
                if unclipped
                    && left >= 0
                    && top_row >= 0
                    && left + bm.bm.width as i32 <= self.agg.width as i32
                    && top_row + bm.bm.rows as i64 <= self.agg.height as i64
                {
                    self.agg.blend_glyph_spans(&g, &bm.bm.buffer, bm.bm.width as usize, &bm.spans, left, top_row as i32);
                } else {
                    let yy = top_row + bm.bm.rows as i64;
                    self.agg.draw_text_image(
                        &g,
                        &bm.bm.buffer,
                        bm.bm.width as usize,
                        bm.bm.rows as usize,
                        left,
                        yy as i32,
                    );
                }
                continue;
            }
            let font = match &mut ft {
                Some((idx, f)) if *idx == gl.font => f,
                _ => {
                    ft = Some((gl.font, FtFont::new(fonts[gl.font].clone())));
                    &mut ft.as_mut().unwrap().1
                }
            };
            font.set_size(gl.size, self.dpi);
            // (0x10000 * [[cos, -sin], [sin, cos]]) @ [[extend, extend*slant], [0, 1]]
            let a = [[65536.0 * cos, 65536.0 * -sin], [65536.0 * sin, 65536.0 * cos]];
            let b = [[gl.extend, gl.extend * gl.slant], [0.0, 1.0]];
            let m = |i: usize, j: usize| a[i][0] * b[0][j] + a[i][1] * b[1][j];
            let matrix = FtMatrix { xx: py_round(m(0, 0)), xy: py_round(m(0, 1)), yx: py_round(m(1, 0)), yy: py_round(m(1, 1)) };
            let delta = (
                py_round(64.0 * (x + gl.dx * cos - gl.dy * sin)),
                py_round(64.0 * (self.height - y + gl.dx * sin + gl.dy * cos)),
            );
            font.set_transform(matrix, delta);
            // Outside the normal canvas range retain render_outline's
            // overflow checks at the actual position.
            let uncached;
            let (bm, left, top) = if delta.0.unsigned_abs().max(delta.1.unsigned_abs()) < 1 << 29 {
                let Some(hit) = self.glyphs.bitmap(font, gl.gid, gc.antialiased) else { continue };
                hit
            } else {
                let Some(bm) = GlyphCache::rasterize(font, gl.gid, gc.antialiased) else { continue };
                uncached = bm;
                (&uncached, uncached.left, uncached.top)
            };
            let yy = height_i - top as i64 + bm.rows as i64;
            self.agg.draw_text_image(&g, &bm.buffer, bm.width as usize, bm.rows as usize, left, yy as i32);
        }
        if boxes.is_empty() {
            return;
        }
        let mut rgba = gc.rgb;
        if gc.forced_alpha {
            rgba.a = gc.alpha;
        }
        let mut gc1 = GcState { linewidth: 0.0, snap: gc.snap, ..GcState::default() };
        gc1.snap = gc.snap;
        for &(mut dx, mut dy, mut w, mut h) in boxes {
            if gc1.snap.is_none() || gc1.snap == Some(true) {
                if w < 1.0 {
                    dx -= (1.0 - w) / 2.0;
                    w = 1.0;
                }
                if h < 1.0 {
                    dy -= (1.0 - h) / 2.0;
                    h = 1.0;
                }
            }
            let path = super::path::closed_path(
                vec![[dx, dy], [dx + w, dy], [dx + w, dy + h], [dx, dy + h], [dx, dy]],
                super::path::SimplifyParams::default(),
            );
            let t = super::transforms::Affine2D::identity().rotate_deg(angle).translate(x, self.height - y);
            self.draw_path(&gc1, &path, &t.0, Some(rgba));
        }
    }
}

/// One glyph to draw: font index into the font list, size, glyph id, the
/// slant/extend of the font and the offset of the glyph from the origin.
#[derive(Clone, Copy, Debug)]
pub struct GlyphDraw {
    pub font: usize,
    pub size: f64,
    pub gid: u32,
    pub slant: f64,
    pub extend: f64,
    pub dx: f64,
    pub dy: f64,
}

/// Uncached `get_text_width_height_descent`.
pub fn text_metrics(s: &str, prop: &FontProperties, ismath: bool, dpi: f64) -> (f64, f64, f64) {
    if ismath {
        return super::mathtext::mathtext_metrics(s, prop, dpi);
    }
    let Some(font) = resolve_font(prop) else { return (0.0, 0.0, 0.0) };
    let fts = font.ft_fonts(prop.size, dpi);
    let refs: Vec<&FtFont> = fts.iter().collect();
    let warn: Vec<bool> = (0..fts.len()).map(|i| Some(i) == font.last_resort).collect();
    let cps: Vec<u32> = s.chars().map(|c| c as u32).collect();
    let (adv, bbox, missing, seen) = crate::font::face::set_text_with_fallbacks(&refs, &cps, &warn);
    note_missing_glyphs(&missing, &seen, &fts);
    (adv as f64 / 64.0, (bbox.y_max - bbox.y_min) as f64 / 64.0, (-bbox.y_min) as f64 / 64.0)
}

thread_local! {
    /// "Glyph missing" warnings to issue (codepoint, font names), like
    /// `FT2Font::set_text`'s `ft_glyph_warn`.
    static MISSING_GLYPHS: RefCell<Vec<(u32, String)>> = const { RefCell::new(Vec::new()) };
}

fn note_missing_glyphs(missing: &[u32], seen: &[usize], fts: &[FtFont]) {
    if missing.is_empty() {
        return;
    }
    let names: Vec<String> = seen.iter().map(|&i| fts[i].sfnt().family_name.clone()).collect();
    let names = names.join(", ");
    MISSING_GLYPHS.with(|m| m.borrow_mut().extend(missing.iter().map(|&c| (c, names.clone()))));
}

/// The missing-glyph warnings recorded since the last call.
pub fn take_missing_glyphs() -> Vec<(u32, String)> {
    MISSING_GLYPHS.with(|m| std::mem::take(&mut *m.borrow_mut()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_labels_on_one_canvas_use_bounded_storage() {
        let mut renderer = Renderer::new(32.0, 32.0, 100.0);
        let prop = FontProperties::from_rc();
        let initial = renderer.get_text_width_height_descent("0", &prop, false);
        for i in 1..2 * MAX_TEXT_METRICS + 1 {
            renderer.get_text_width_height_descent(&i.to_string(), &prop, false);
            assert!(renderer.text.metrics.len() <= MAX_TEXT_METRICS);
        }
        assert_eq!(renderer.text.metrics.len(), 1);
        assert_eq!(initial, renderer.get_text_width_height_descent("0", &prop, false));
    }
}
