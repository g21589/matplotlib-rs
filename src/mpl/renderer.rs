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

/// The `FT_LOAD_*` flags of raster text: matplotlib's
/// `backend_agg.get_hinting_flag()`.
pub fn raster_load_flags() -> u32 {
    face::load_flags::from_rc(&super::rc::rc().string("text.hinting"))
}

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
    /// the sized fonts (and load flags) `bounds` holds the glyphs of
    sized_font: Option<(Arc<ResolvedFont>, f64, f64, u32)>,
    bounds: face::GlyphBounds,
}

// Keep an entire 5,400-label grouped plot while bounding changing labels.
const MAX_TEXT_METRICS: usize = 8192;

impl TextCache {
    fn measure(&mut self, s: &str, prop: &FontProperties, dpi: f64) -> Metrics {
        let Some(font) = resolve_font(prop) else {
            return Metrics { size: (0.0, 0.0, 0.0), shaped: None };
        };
        let flags = raster_load_flags();
        if !matches!(&self.sized_font, Some((f, size, d, fl)) if Arc::ptr_eq(f, &font) && *size == prop.size && *d == dpi && *fl == flags) {
            self.bounds.clear();
            self.sized_font = Some((font.clone(), prop.size, dpi, flags));
        }
        let fts = font.ft_fonts(prop.size, dpi, flags);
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
    /// non-rasterized artist (stop a pending rasterization), and inside a
    /// rasterized group what it does once an artist is drawn (restart
    /// rasterizing if the figure's `suppressComposite`).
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

/// The path effects of the artist being drawn (matplotlib's
/// `PathEffectRenderer`): while a renderer holds them, its drawing calls are
/// made through them, and they draw with the renderer without them.
pub trait PathEffects: Send + Sync + std::fmt::Debug {
    fn draw_path(&self, r: &mut Renderer, gc: &GcState, path: &Path, trans: &Mat, face: Option<Rgba>);
    #[allow(clippy::too_many_arguments)]
    fn draw_markers(&self, r: &mut Renderer, gc: &GcState, marker: &Path, marker_trans: &Mat, path: &Path, trans: &Mat, face: Option<Rgba>);
    #[allow(clippy::too_many_arguments)]
    fn draw_path_collection(
        &self,
        r: &mut Renderer,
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
    /// `draw_text` (matplotlib draws the text as a path through the effects)
    #[allow(clippy::too_many_arguments)]
    fn draw_text(&self, r: &mut Renderer, gc: &GcState, x: f64, y: f64, s: &str, prop: &FontProperties, angle: f64, ismath: bool);
    /// Identity of the underlying object (e.g. a Python list of effects).
    fn ident(&self) -> usize;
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
    /// size, transform, antialiasing and load flags of the images
    style: Option<(crate::font::face::SizeMetrics, FtMatrix, bool, u32)>,
    images: HashMap<(u32, u8, u8), GlyphBitmap>,
    bytes: usize,
}

impl GlyphCache {
    fn rasterize(font: &FtFont, gid: u32, aa: bool) -> Option<GlyphBitmap> {
        // (non-antialiased text: FreeType's monochrome rasterizer)
        if aa { font.render_glyph(gid) } else { font.render_glyph_mono(gid) }.ok()
    }

    fn bitmap(&mut self, font: &FtFont, gid: u32, aa: bool) -> Option<(&GlyphBitmap, i32, i32)> {
        let style = (font.size, font.matrix, aa, font.load_flags);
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
    /// the draw in progress, left on the texts it draws (see
    /// [`super::text::DrawStamp`])
    pub draw_stamp: Option<std::sync::Arc<super::text::StampToken>>,
    /// the path effects of the artist being drawn (see [`Renderer::with_effects`])
    pub effects: Option<Arc<dyn PathEffects>>,
}

/// A glyph image with its runs of non-zero coverage, (row, x0, x1).
pub(crate) struct GlyphStamp {
    pub(crate) bm: GlyphBitmap,
    pub(crate) runs: Vec<(i32, i32, i32)>,
}

impl GlyphStamp {
    fn new(bm: GlyphBitmap) -> GlyphStamp {
        let mut runs = Vec::new();
        for (row, line) in bm.buffer.chunks_exact((bm.width as usize).max(1)).take(bm.rows as usize).enumerate() {
            let mut x = 0;
            for run in line.chunk_by(|a, b| (*a == 0) == (*b == 0)) {
                if run[0] != 0 {
                    runs.push((row as i32, x, x + run.len() as i32));
                }
                x += run.len() as i32;
            }
        }
        GlyphStamp { bm, runs }
    }
}

/// Glyph images by font, size, glyph and subpixel position (1/64 pixel); None
/// for a glyph that draws nothing.
pub(crate) type GlyphMap = HashMap<(usize, u64, u32, u8, u8), Option<Arc<GlyphStamp>>, super::FastBuildHasher>;

/// The images of the glyphs of one font at one size, placed as
/// `draw_text_glyphs_and_boxes` places the glyphs of unrotated text, for the
/// labels of axes with very many ticks.  Each worker has its own.
pub(crate) struct GlyphStamps<'a> {
    font: &'a ResolvedFont,
    height: f64,
    dpi: f64,
    flags: u32,
    antialiased: bool,
    /// those there are already, and those made since
    known: &'a GlyphMap,
    new: GlyphMap,
}

impl<'a> GlyphStamps<'a> {
    pub(crate) fn new(renderer: &Renderer, font: &'a ResolvedFont, antialiased: bool, known: &'a GlyphMap) -> GlyphStamps<'a> {
        GlyphStamps {
            font,
            height: renderer.height,
            dpi: renderer.dpi,
            flags: raster_load_flags(),
            antialiased,
            known,
            new: HashMap::default(),
        }
    }

    /// The images made, for the next draw.
    pub(crate) fn into_new(self) -> GlyphMap {
        self.new
    }

    /// The image of the glyph *gl* of a text at (x, y), and the buffer
    /// column and row of its top left pixel; None if it draws nothing.
    pub(crate) fn get(&mut self, gl: &GlyphDraw, x: f64, y: f64) -> Option<(Arc<GlyphStamp>, i32, i32)> {
        let (dx, dy) = (py_round(64.0 * (x + gl.dx)), py_round(64.0 * (self.height - y + gl.dy)));
        if dx.unsigned_abs().max(dy.unsigned_abs()) >= 1 << 29 {
            // (millions of pixels off the canvas)
            return None;
        }
        let key = (gl.font, gl.size.to_bits(), gl.gid, (dx & 63) as u8, (dy & 63) as u8);
        let stamp = match self.known.get(&key).or_else(|| self.new.get(&key)) {
            Some(s) => s.clone(),
            None => {
                let mut font = FtFont::new(self.font.fonts[gl.font].clone());
                font.load_flags = self.flags;
                font.set_size(gl.size, self.dpi);
                font.set_transform(FtMatrix::IDENTITY, (dx & 63, dy & 63));
                let s = GlyphCache::rasterize(&font, gl.gid, self.antialiased).map(|bm| Arc::new(GlyphStamp::new(bm)));
                self.new.insert(key, s.clone());
                s
            }
        }?;
        let left = stamp.bm.left + (dx >> 6) as i32;
        let top = self.height as i64 - (stamp.bm.top as i64 + (dy >> 6));
        Some((stamp, left, top as i32))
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
            draw_stamp: None,
            effects: None,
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
            draw_stamp: None,
            effects: None,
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
            draw_stamp: None,
            effects: None,
        }
    }

    /// Run `f` with *effects* as the path effects of the drawing calls it
    /// makes (matplotlib's ``renderer = PathEffectRenderer(effects,
    /// renderer)`` in an artist's ``draw``).
    pub fn with_effects<R>(&mut self, effects: Option<&Arc<dyn PathEffects>>, f: impl FnOnce(&mut Renderer) -> R) -> R {
        if effects.is_none() && self.effects.is_none() {
            return f(self);
        }
        let prev = std::mem::replace(&mut self.effects, effects.cloned());
        let res = f(self);
        self.effects = prev;
        res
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

    /// Called when a (non-rasterized) artist starts drawing (see
    /// `ForeignRenderer::artist_start`).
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
        if let Some(e) = self.effects.take() {
            e.draw_path(self, gc, path, trans, face);
            self.effects = Some(e);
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
        if let Some(e) = self.effects.take() {
            e.draw_markers(self, gc, marker, marker_trans, path, trans, face);
            self.effects = Some(e);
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
        if let Some(e) = self.effects.take() {
            e.draw_path_collection(
                self,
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
            self.effects = Some(e);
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
        if let Some(e) = self.effects.take() {
            e.draw_text(self, gc, x, y, s, prop, angle, ismath);
            self.effects = Some(e);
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
        let Some(font) = resolve_font(prop) else { return };
        let glyphs = self.shaped(s, prop, &font);
        self.draw_text_glyphs_and_boxes(gc, x, y, angle, &font.fonts, &glyphs, &[]);
    }

    /// The glyphs of plain text in *font*, that of *prop* (those shaped to
    /// measure the text, if it was).
    pub(crate) fn shaped(&self, s: &str, prop: &FontProperties, font: &Arc<ResolvedFont>) -> Arc<[GlyphDraw]> {
        let key = MetricsKey::new(s, prop, false, self.dpi);
        let cached = self.text.metrics.get(&key).and_then(|m| m.shaped.as_ref());
        match cached {
            Some((f, glyphs)) if f.as_ptr() == Arc::as_ptr(font) => glyphs.clone(),
            _ => {
                let fts = font.ft_fonts(prop.size, self.dpi, raster_load_flags());
                let refs: Vec<_> = fts.iter().collect();
                let cps: Vec<_> = s.chars().map(|c| c as u32).collect();
                draw_glyphs(&face::layout_with_fallbacks(&refs, &cps), prop.size).into()
            }
        }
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
        let flags = raster_load_flags();
        let mut ft: Option<(usize, FtFont)> = None;
        for gl in glyphs {
            let font = match &mut ft {
                Some((idx, f)) if *idx == gl.font => f,
                _ => {
                    let mut f = FtFont::new(fonts[gl.font].clone());
                    f.load_flags = flags;
                    ft = Some((gl.font, f));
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
    let fts = font.ft_fonts(prop.size, dpi, raster_load_flags());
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

/// Run *f*, giving the missing-glyph warnings it records on this thread apart
/// from the earlier ones.
pub(crate) fn collect_missing_glyphs<R>(f: impl FnOnce() -> R) -> (R, Vec<(u32, String)>) {
    let earlier = take_missing_glyphs();
    let out = f();
    let new = MISSING_GLYPHS.with(|m| std::mem::replace(&mut *m.borrow_mut(), earlier));
    (out, new)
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
