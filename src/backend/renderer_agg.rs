//! Port of matplotlib's `RendererAgg` (`src/_backend_agg.h/.cpp`).

use crate::agg::basics::*;
use crate::agg::curves::ConvCurve;
use crate::agg::pixfmt::*;
use crate::agg::rasterizer::RasterizerScanlineAa;
use crate::agg::renderer::*;
use crate::agg::scanline::*;
use crate::agg::stroke::*;
use crate::agg::trans_affine::{ConvTransform, TransAffine};

use super::path_converters::*;
pub use super::verts::Verts;

/// A matplotlib `Path`: vertices, optional codes and simplification info.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MplPath {
    pub vertices: Verts,
    pub codes: Option<Vec<u8>>,
    pub should_simplify: bool,
    pub simplify_threshold: f64,
}

impl MplPath {
    pub fn new(vertices: impl Into<Verts>, codes: Option<Vec<u8>>) -> Self {
        MplPath { vertices: vertices.into(), codes, should_simplify: false, simplify_threshold: 1.0 / 9.0 }
    }
    #[inline]
    pub fn total_vertices(&self) -> usize {
        self.vertices.len()
    }
    #[inline]
    pub fn has_codes(&self) -> bool {
        self.codes.is_some()
    }
    pub fn iter(&self) -> PathIter<'_> {
        PathIter { path: self, i: 0 }
    }
}

/// `mpl::PathIterator`.
pub struct PathIter<'a> {
    path: &'a MplPath,
    i: usize,
}

impl<'a> VertexSource for PathIter<'a> {
    #[inline]
    fn rewind(&mut self, path_id: u32) {
        self.i = path_id as usize;
    }
    #[inline]
    fn vertex(&mut self, x: &mut f64, y: &mut f64) -> u32 {
        let n = self.path.vertices.len();
        if self.i >= n {
            *x = 0.0;
            *y = 0.0;
            return PATH_CMD_STOP;
        }
        let idx = self.i;
        self.i += 1;
        let v = self.path.vertices[idx];
        *x = v[0];
        *y = v[1];
        match &self.path.codes {
            Some(c) => c[idx] as u32,
            None => {
                if idx == 0 {
                    PATH_CMD_MOVE_TO
                } else {
                    PATH_CMD_LINE_TO
                }
            }
        }
    }
}

/// The vertices (and codes) of a path kept elsewhere, as `PathIter` gives
/// those of a `MplPath`.
pub struct SlicePath<'a> {
    verts: &'a [[f64; 2]],
    codes: Option<&'a [u8]>,
    i: usize,
}

impl<'a> SlicePath<'a> {
    pub fn new(verts: &'a [[f64; 2]], codes: Option<&'a [u8]>) -> Self {
        SlicePath { verts, codes, i: 0 }
    }
}

impl VertexSource for SlicePath<'_> {
    #[inline]
    fn rewind(&mut self, path_id: u32) {
        self.i = path_id as usize;
    }
    #[inline]
    fn vertex(&mut self, x: &mut f64, y: &mut f64) -> u32 {
        if self.i >= self.verts.len() {
            *x = 0.0;
            *y = 0.0;
            return PATH_CMD_STOP;
        }
        let idx = self.i;
        self.i += 1;
        let v = self.verts[idx];
        *x = v[0];
        *y = v[1];
        match self.codes {
            Some(c) => c[idx] as u32,
            None => {
                if idx == 0 {
                    PATH_CMD_MOVE_TO
                } else {
                    PATH_CMD_LINE_TO
                }
            }
        }
    }
}

/// The paths of a path collection: a list of paths, or the quadrilaterals
/// of a mesh generated on the fly.
pub trait PathList: Sync {
    type Path<'a>: CollectionPath
    where
        Self: 'a;
    fn len(&self) -> usize;
    fn path(&self, i: usize) -> Self::Path<'_>;
}

/// A path of a `PathList`.
pub trait CollectionPath {
    type Iter<'a>: VertexSource
    where
        Self: 'a;
    fn iter(&self) -> Self::Iter<'_>;
    fn total_vertices(&self) -> usize;

    /// Can this path bypass curve flattening and NaN removal?
    fn finite_polygon(&self, _trans: &TransAffine) -> bool {
        false
    }
}

impl PathList for [MplPath] {
    type Path<'a> = &'a MplPath;
    #[inline]
    fn len(&self) -> usize {
        <[MplPath]>::len(self)
    }
    #[inline]
    fn path(&self, i: usize) -> &MplPath {
        &self[i]
    }
}

impl CollectionPath for &MplPath {
    type Iter<'a>
        = PathIter<'a>
    where
        Self: 'a;
    #[inline]
    fn iter(&self) -> PathIter<'_> {
        MplPath::iter(self)
    }
    #[inline]
    fn total_vertices(&self) -> usize {
        MplPath::total_vertices(self)
    }

    fn finite_polygon(&self, trans: &TransAffine) -> bool {
        if let Some(codes) = &self.codes {
            if !codes.iter().all(|&code| matches!(code as u32, PATH_CMD_MOVE_TO | PATH_CMD_LINE_TO | CLOSEPOLY))
            {
                return false;
            }
        }
        self.vertices.iter().all(|&[mut x, mut y]| {
            trans.transform(&mut x, &mut y);
            x.is_finite() && y.is_finite()
        })
    }
}

/// The quadrilaterals of a `draw_quad_mesh` call, as matplotlib's
/// `QuadMeshGenerator` gives them: path i is quad (m, n) = (i % width,
/// i / width), five vertices (closed, without codes) of the (rows, cols, 2)
/// coordinate array.
pub struct QuadMesh<'a> {
    pub coords: &'a [f64],
    pub cols: usize,
    pub width: usize,
    pub height: usize,
}

impl PathList for QuadMesh<'_> {
    type Path<'a>
        = Quad
    where
        Self: 'a;
    #[inline]
    fn len(&self) -> usize {
        self.width * self.height
    }
    #[inline]
    fn path(&self, i: usize) -> Quad {
        let (m, n) = (i % self.width, i / self.width);
        let mut v = [[0.0; 2]; 5];
        for (idx, p) in v.iter_mut().enumerate() {
            let mm = m + ((idx & 2) >> 1);
            let nn = n + (((idx + 1) & 2) >> 1);
            let o = (nn * self.cols + mm) * 2;
            *p = [self.coords[o], self.coords[o + 1]];
        }
        Quad(v)
    }
}

/// A quadrilateral of a `QuadMesh` (closed by repeating its first vertex).
pub struct Quad(pub [[f64; 2]; 5]);

pub struct QuadIter<'a> {
    v: &'a [[f64; 2]; 5],
    i: usize,
}

impl VertexSource for QuadIter<'_> {
    #[inline]
    fn rewind(&mut self, path_id: u32) {
        self.i = path_id as usize;
    }
    #[inline]
    fn vertex(&mut self, x: &mut f64, y: &mut f64) -> u32 {
        if self.i >= 5 {
            *x = 0.0;
            *y = 0.0;
            return PATH_CMD_STOP;
        }
        let idx = self.i;
        self.i += 1;
        [*x, *y] = self.v[idx];
        if idx == 0 {
            PATH_CMD_MOVE_TO
        } else {
            PATH_CMD_LINE_TO
        }
    }
}

impl CollectionPath for Quad {
    type Iter<'a> = QuadIter<'a>;
    #[inline]
    fn iter(&self) -> QuadIter<'_> {
        QuadIter { v: &self.0, i: 0 }
    }
    #[inline]
    fn total_vertices(&self) -> usize {
        5
    }
}

/// Dash pattern in points: offset and (on, off) pairs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dashes {
    pub offset: f64,
    pub dashes: Vec<(f64, f64)>,
}

impl Dashes {
    /// Build from a matplotlib dash sequence (odd lengths repeat twice).
    pub fn from_seq(offset: f64, seq: &[f64]) -> Self {
        let n = seq.len();
        let mut d = Dashes { offset, dashes: Vec::new() };
        if n == 0 {
            return d;
        }
        let len = if n % 2 == 1 { 2 * n } else { n };
        let mut i = 0;
        while i < len {
            d.dashes.push((seq[i % n], seq[(i + 1) % n]));
            i += 2;
        }
        d
    }

    fn dash_to_stroke(&self, dash: &mut VcgenDash, dpi: f64, isaa: bool) {
        let scaleddpi = dpi / 72.0;
        for &(v0, v1) in &self.dashes {
            let mut val0 = v0 * scaleddpi;
            let mut val1 = v1 * scaleddpi;
            if !isaa {
                val0 = (val0 as i32) as f64 + 0.5;
                val1 = (val1 as i32) as f64 + 0.5;
            }
            dash.add_dash(val0, val1);
        }
        dash.dash_start(self.offset * scaleddpi);
    }
}

#[derive(Clone, Debug)]
pub struct ClipPath {
    pub path: std::sync::Arc<MplPath>,
    pub trans: TransAffine,
}

#[derive(Clone, Debug)]
pub struct Hatch {
    pub path: MplPath,
    pub color: Rgba,
    pub linewidth: f64,
}

/// `GCAgg`.
#[derive(Clone, Debug)]
pub struct Gc {
    pub linewidth: f64,
    pub alpha: f64,
    pub forced_alpha: bool,
    pub color: Rgba,
    pub isaa: bool,
    pub cap: LineCap,
    pub join: LineJoin,
    /// (x1, y1, x2, y2) in display coordinates (origin bottom-left), or None.
    pub cliprect: Option<[f64; 4]>,
    pub clippath: Option<ClipPath>,
    pub dashes: Dashes,
    pub snap_mode: SnapMode,
    pub hatch: Option<Hatch>,
    pub sketch: Option<(f64, f64, f64)>,
}

impl Default for Gc {
    fn default() -> Self {
        Gc {
            linewidth: 1.0,
            alpha: 1.0,
            forced_alpha: false,
            color: Rgba::new(0.0, 0.0, 0.0, 1.0),
            isaa: true,
            cap: LineCap::Butt,
            join: LineJoin::Round,
            cliprect: None,
            clippath: None,
            dashes: Dashes::default(),
            snap_mode: SnapMode::Auto,
            hatch: None,
            sketch: None,
        }
    }
}

impl Gc {
    fn cliprect_d(&self) -> [f64; 4] {
        self.cliprect.unwrap_or([0.0; 4])
    }
}

impl<P: PixFmt> PixFmt for &mut P {
    #[inline(always)]
    fn width(&self) -> u32 {
        (**self).width()
    }
    #[inline(always)]
    fn height(&self) -> u32 {
        (**self).height()
    }
    #[inline(always)]
    fn copy_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8) {
        (**self).copy_hline(x, y, len, c)
    }
    #[inline(always)]
    fn blend_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, cover: u8) {
        (**self).blend_hline(x, y, len, c, cover)
    }
    #[inline(always)]
    fn blend_solid_hspan(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, covers: &[u8]) {
        (**self).blend_solid_hspan(x, y, len, c, covers)
    }
    #[inline(always)]
    fn blend_color_hspan(&mut self, x: i32, y: i32, len: u32, colors: &[Rgba8], covers: Option<&[u8]>, cover: u8) {
        (**self).blend_color_hspan(x, y, len, colors, covers, cover)
    }
}

/// Key identifying the most recently rendered clip path.
#[derive(Clone, PartialEq)]
struct ClipKey {
    ptr: usize,
    trans: TransAffine,
}

pub struct RendererAgg {
    pub width: u32,
    pub height: u32,
    pub dpi: f64,
    pub pixf: PixfmtRgba32,
    ras: RasterizerScanlineAa,
    alpha_mask: Option<AlphaMask>,
    last_clip: Option<ClipKey>,
    hatch_size: u32,
    fill_color: Rgba,
    /// scanline buffers reused by `render_current` (each use resets them)
    sl_p8: ScanlineP8,
    sl_bin: ScanlineBin,
    /// A rectangle of the image known to be one colour (after `clear`,
    /// and after an opaque integer-aligned rectangle fill such as the
    /// figure patch): an opaque fill of the same colour inside it -- the
    /// axes patch on the figure patch -- draws nothing.  Every other
    /// drawing operation clears it.
    uniform: Option<(i32, i32, i32, i32, Rgba8)>,
    /// A `clear` not yet applied to the buffer: the first opaque
    /// full-canvas rectangle fill (the figure patch) absorbs it, so the
    /// buffer is written once instead of cleared and then filled.  Any
    /// other operation that reads or writes pixels flushes it first
    /// (`flush_clear`), so the image is always the sequential one.
    pending_clear: Option<Rgba8>,
}

#[derive(Clone, Copy)]
enum Face {
    None,
    Some(Rgba8),
}

impl RendererAgg {
    pub fn new(width: u32, height: u32, dpi: f64) -> Self {
        let mut r = RendererAgg {
            width,
            height,
            dpi,
            // Zero-initialized (calloc: large buffers are untouched zero
            // pages until the deferred clear or the figure patch fills
            // them, so this costs no extra pass over the pixels).
            pixf: PixfmtRgba32::new(width, height),
            ras: RasterizerScanlineAa::new(),
            alpha_mask: None,
            last_clip: None,
            hatch_size: dpi as u32,
            fill_color: Rgba::new(1.0, 1.0, 1.0, 0.0),
            sl_p8: ScanlineP8::new(),
            sl_bin: ScanlineBin::new(),
            uniform: None,
            pending_clear: None,
        };
        r.clear();
        r
    }

    /// Clear the image to the fill colour, deferred: see `pending_clear`.
    pub fn clear(&mut self) {
        let c = self.fill_color.to_rgba8();
        self.pending_clear = Some(c);
        self.uniform = Some((0, 0, self.width as i32, self.height as i32, c));
    }

    /// Apply a deferred clear, if any.  Every operation that reads or
    /// writes pixels calls this first (except an opaque full-canvas
    /// rectangle fill, which absorbs the clear instead).
    pub fn flush_clear(&mut self) {
        if let Some(c) = self.pending_clear.take() {
            self.pixf.fill_rect(0, 0, self.width as i32, self.height as i32, &c);
            self.uniform = Some((0, 0, self.width as i32, self.height as i32, c));
        }
    }

    pub fn has_pending_clear(&self) -> bool {
        self.pending_clear.is_some()
    }

    /// Forget the uniform rectangle (the buffer was changed elsewhere).
    pub fn invalidate_uniform(&mut self) {
        self.flush_clear();
        self.uniform = None;
    }

    #[inline]
    pub fn points_to_pixels(&self, points: f64) -> f64 {
        points * self.dpi / 72.0
    }

    /// RGBA buffer (top row first).
    pub fn buffer(&mut self) -> &[u8] {
        self.flush_clear();
        &self.pixf.buf
    }

    fn set_clipbox_ras(ras: &mut RasterizerScanlineAa, cliprect: [f64; 4], width: u32, height: u32) {
        let [x1, y1, x2, y2] = cliprect;
        if x1 != 0.0 || y1 != 0.0 || x2 != 0.0 || y2 != 0.0 {
            ras.clip_box(
                ((x1 + 0.5).floor() as i32).max(0) as f64,
                ((height as f64 - y1 + 0.5).floor() as i32).max(0) as f64,
                ((x2 + 0.5).floor() as i32).min(width as i32) as f64,
                ((height as f64 - y2 + 0.5).floor() as i32).min(height as i32) as f64,
            );
        } else {
            ras.clip_box(0.0, 0.0, width as f64, height as f64);
        }
    }

    fn set_clipbox_rb<P: PixFmt>(rb: &mut RendererBase<P>, cliprect: [f64; 4], width: u32, height: u32) {
        let [x1, y1, x2, y2] = cliprect;
        if x1 != 0.0 || y1 != 0.0 || x2 != 0.0 || y2 != 0.0 {
            rb.clip_box(
                ((x1 + 0.5).floor() as i32).max(0),
                ((height as f64 - y1 + 0.5).floor() as i32).max(0),
                ((x2 + 0.5).floor() as i32).min(width as i32),
                ((height as f64 - y2 + 0.5).floor() as i32).min(height as i32),
            );
        } else {
            rb.clip_box(0, 0, width as i32, height as i32);
        }
    }

    /// `render_clippath`: rasterize the clip path into the alpha mask.
    fn render_clippath(&mut self, clippath: &Option<ClipPath>, snap_mode: SnapMode) -> bool {
        let cp = match clippath {
            Some(cp) if cp.path.total_vertices() != 0 => cp,
            _ => return false,
        };
        let key = ClipKey { ptr: std::sync::Arc::as_ptr(&cp.path) as usize, trans: cp.trans };
        if self.last_clip.as_ref() != Some(&key) {
            if self.alpha_mask.is_none() {
                self.alpha_mask = Some(AlphaMask::new(self.width, self.height));
            }
            let mut trans = cp.trans;
            trans.multiply(&TransAffine::scaling(1.0, -1.0));
            trans.multiply(&TransAffine::translation(0.0, self.height as f64));

            let mask = self.alpha_mask.as_mut().unwrap();
            mask.clear();

            let path = &*cp.path;
            let transformed = ConvTransform::new(path.iter(), trans);
            let nan_removed = PathNanRemover::new(transformed, true, path.has_codes());
            let snapped = PathSnapper::new(nan_removed, snap_mode, path.total_vertices(), 0.0);
            let simplified =
                PathSimplifier::new(snapped, path.should_simplify && !path.has_codes(), path.simplify_threshold);
            let mut curved = ConvCurve::new(simplified);
            self.ras.add_path(&mut curved);
            let mut rb = RendererBase::new(PixfmtGray8 { mask });
            let mut sl = ScanlineU8::new(None);
            render_scanlines_aa_solid(&mut self.ras, &mut sl, &mut rb, &Rgba8::new(255, 255, 255, 255));
            self.last_clip = Some(key);
        }
        true
    }

    /// `_draw_path`: render face (+hatch) and stroke of a converted path.
    fn draw_path_inner<V: VertexSource>(&mut self, path: &mut V, has_clippath: bool, face: Face, gc: &Gc) {
        let width = self.width;
        let height = self.height;

        // Render face
        if let Face::Some(fc) = face {
            self.ras.add_path(path);
            self.render_current(gc.isaa, has_clippath, &fc, false);
        }

        // Render hatch
        if let Some(hatch) = &gc.hatch {
            if hatch.path.total_vertices() != 0 {
                self.render_hatch(path, has_clippath, hatch, gc, width, height);
            }
        }

        // Render stroke
        if gc.linewidth != 0.0 {
            let mut linewidth = self.points_to_pixels(gc.linewidth);
            if !gc.isaa {
                linewidth = if linewidth < 0.5 { 0.5 } else { mpl_round(linewidth) };
            }
            if gc.dashes.dashes.is_empty() {
                let mut stroke = conv_stroke(&mut *path);
                stroke.generator.width(self.points_to_pixels(gc.linewidth));
                stroke.generator.line_cap(gc.cap);
                stroke.generator.line_join(gc.join);
                stroke.generator.miter_limit(self.points_to_pixels(gc.linewidth));
                self.ras.add_path(&mut stroke);
            } else {
                let mut dash = conv_dash(&mut *path);
                gc.dashes.dash_to_stroke(&mut dash.generator, self.dpi, gc.isaa);
                let mut stroke = conv_stroke(dash);
                stroke.generator.line_cap(gc.cap);
                stroke.generator.line_join(gc.join);
                stroke.generator.width(linewidth);
                stroke.generator.miter_limit(self.points_to_pixels(gc.linewidth));
                self.ras.add_path(&mut stroke);
            }
            let c = gc.color.to_rgba8();
            self.render_current(gc.isaa, has_clippath, &c, true);
        }
    }

    /// Render whatever is in the rasterizer with a solid colour.
    fn render_current(&mut self, isaa: bool, has_clippath: bool, c: &Rgba8, is_stroke: bool) {
        if isaa {
            if has_clippath {
                let mask = self.alpha_mask.as_ref().unwrap();
                let pfa = PixfmtAmaskAdaptor::new(&mut self.pixf, mask);
                let mut rb = RendererBase::new(pfa);
                let mut sl = ScanlineU8::new(None);
                render_scanlines_aa_solid(&mut self.ras, &mut sl, &mut rb, c);
            } else {
                let mut rb = RendererBase::new(&mut self.pixf);
                render_scanlines_aa_solid(&mut self.ras, &mut self.sl_p8, &mut rb, c);
            }
        } else if has_clippath {
            let mask = self.alpha_mask.as_ref().unwrap();
            let pfa = PixfmtAmaskAdaptor::new(&mut self.pixf, mask);
            let mut rb = RendererBase::new(pfa);
            let mut sl = ScanlineU8::new(None);
            render_scanlines_bin_solid(&mut self.ras, &mut sl, &mut rb, c);
        } else {
            let mut rb = RendererBase::new(&mut self.pixf);
            if is_stroke {
                render_scanlines_bin_solid(&mut self.ras, &mut self.sl_bin, &mut rb, c);
            } else {
                render_scanlines_bin_solid(&mut self.ras, &mut self.sl_p8, &mut rb, c);
            }
        }
    }

    fn render_hatch<V: VertexSource>(
        &mut self,
        path: &mut V,
        has_clippath: bool,
        hatch: &Hatch,
        gc: &Gc,
        _width: u32,
        _height: u32,
    ) {
        // Reset any clipping that may be in effect, since we'll be
        // drawing the hatch in a scratch buffer at origin (0, 0)
        self.ras.reset_clipping();

        let hs = self.hatch_size;
        let mut hatch_trans = TransAffine::identity();
        hatch_trans.multiply(&TransAffine::scaling(1.0, -1.0));
        hatch_trans.multiply(&TransAffine::translation(0.0, 1.0));
        hatch_trans.multiply(&TransAffine::scaling(hs as f64, hs as f64));

        let mut hatch_buf = PixfmtRgba32::new(hs, hs);
        {
            let mut rb = RendererBase::new(&mut hatch_buf);
            rb.clear(&self.fill_color.to_rgba8());
            let hcolor = hatch.color.to_rgba8();
            let mut sl = ScanlineP8::new();
            {
                let t = ConvTransform::new(hatch.path.iter(), hatch_trans);
                let mut curve = ConvCurve::new(t);
                self.ras.add_path(&mut curve);
            }
            render_scanlines_aa_solid(&mut self.ras, &mut sl, &mut rb, &hcolor);
            {
                let t = ConvTransform::new(hatch.path.iter(), hatch_trans);
                let curve = ConvCurve::new(t);
                let mut stroke = conv_stroke(curve);
                stroke.generator.width(self.points_to_pixels(hatch.linewidth));
                stroke.generator.line_cap(LineCap::Square);
                self.ras.add_path(&mut stroke);
            }
            render_scanlines_aa_solid(&mut self.ras, &mut sl, &mut rb, &hcolor);
        }

        // Put clipping back on, if originally set on entry to this function
        Self::set_clipbox_ras(&mut self.ras, gc.cliprect_d(), self.width, self.height);
        if has_clippath {
            self.last_clip = None;
            self.render_clippath(&gc.clippath, gc.snap_mode);
        }

        // Transfer the hatch to the main image buffer
        let mut gen = PatternSpan { img: &hatch_buf };
        self.ras.add_path(path);
        if has_clippath {
            let mask = self.alpha_mask.as_ref().unwrap();
            let pfa = PixfmtAmaskAdaptor::new(&mut self.pixf, mask);
            let mut rb = RendererBase::new(pfa);
            let mut sl = ScanlineP8::new();
            render_scanlines_aa(&mut self.ras, &mut sl, &mut rb, &mut gen);
        } else {
            let mut rb = RendererBase::new(&mut self.pixf);
            let mut sl = ScanlineP8::new();
            render_scanlines_aa(&mut self.ras, &mut sl, &mut rb, &mut gen);
        }
    }

    /// `draw_path(gc, path, trans, face)`.  `face` must already include the
    /// alpha adjustments made by the Python wrapper.
    pub fn draw_path(&mut self, gc: &Gc, path: &MplPath, trans: &TransAffine, face: Option<Rgba>) {
        let face = match face {
            Some(f) if f.a != 0.0 => Face::Some(f.to_rgba8()),
            _ => Face::None,
        };
        if self.draw_opaque_rect(gc, path, trans, face) {
            return;
        }
        self.flush_clear();
        self.uniform = None;

        self.ras.reset_clipping();
        Self::set_clipbox_ras(&mut self.ras, gc.cliprect_d(), self.width, self.height);
        let has_clippath = self.render_clippath(&gc.clippath, gc.snap_mode);

        let trans = Self::path_trans(trans, self.height);
        let has_hatch = gc.hatch.as_ref().map(|h| h.path.total_vertices() != 0).unwrap_or(false);
        let clip = matches!(face, Face::None) && !has_hatch;
        // On an entirely visible polyline the NaN remover, clipper,
        // auto-snapper (>1024 vertices) and curve converter are identities.
        // Keep the same simplifier and stroke rasterizer, including dashes.
        if clip && path.should_simplify && !path.has_codes() && path.total_vertices() > 1024
            && gc.snap_mode != SnapMode::True && gc.sketch.is_none()
        {
            let bounds = RectD::new(-1.0, -1.0, self.width as f64 + 1.0, self.height as f64 + 1.0);
            if path.vertices.iter().all(|&[mut x, mut y]| {
                trans.transform(&mut x, &mut y);
                bounds.hit_test(x, y)
            }) {
                let points = ConvTransform::new(path.iter(), trans);
                let mut line = PathSimplifier::new(points, true, path.simplify_threshold);
                self.draw_path_inner(&mut line, has_clippath, face, gc);
                return;
            }
        }
        let curve = path_pipeline(
            path.iter(),
            path.total_vertices(),
            path.has_codes(),
            path.should_simplify,
            path.simplify_threshold,
            trans,
            clip,
            gc,
            self.dpi,
            self.width,
            self.height,
        );
        match gc.sketch {
            Some((scale, length, randomness)) => {
                let mut sketch = Sketch::new(curve, scale, length, randomness);
                self.draw_path_inner(&mut sketch, has_clippath, face, gc);
            }
            None => {
                let mut curve = curve;
                self.draw_path_inner(&mut curve, has_clippath, face, gc);
            }
        }
    }


    /// `draw_path` of an opaque integer-aligned rectangle with no stroke,
    /// hatch, clip path or sketch (the figure and axes patches): pattern
    /// fill it directly, or skip it when it lies inside the uniform
    /// rectangle of the same colour.  False when the path is not such a
    /// rectangle (nothing drawn then).
    fn draw_opaque_rect(&mut self, gc: &Gc, path: &MplPath, trans: &TransAffine, face: Face) -> bool {
        let Face::Some(fc) = face else { return false };
        if fc.a != 255
            || gc.linewidth != 0.0
            || gc.sketch.is_some()
            || gc.hatch.as_ref().is_some_and(|h| h.path.total_vertices() != 0)
            || gc.clippath.as_ref().is_some_and(|cp| cp.path.total_vertices() != 0)
            || path.vertices.len() > 8
        {
            return false;
        }
        // One subpath only: a MOVETO, LINETOs, and an optional final
        // CLOSEPOLY.  The CLOSEPOLY vertex is not a corner (the fill
        // closes back to the MOVETO point and ignores it), so a
        // triangle whose CLOSEPOLY vertex happens to be the fourth
        // bounding-box corner must not be claimed; likewise a second
        // MOVETO starts another subpath whose fill is not this box.
        let mut nverts = path.vertices.len();
        if let Some(codes) = &path.codes {
            if codes.len() != nverts || codes.first() != Some(&1) {
                return false;
            }
            let body = if codes.last() == Some(&79) {
                nverts -= 1;
                &codes[..nverts]
            } else {
                &codes[..]
            };
            if body[1..].iter().any(|&c| c != 2) {
                return false;
            }
        }
        let t = Self::path_trans(trans, self.height);
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(nverts);
        for v in path.vertices.iter().take(nverts) {
            let (mut x, mut y) = (v[0], v[1]);
            t.transform(&mut x, &mut y);
            if !(x.is_finite() && y.is_finite()) {
                return false;
            }
            pts.push((x, y));
        }
        // The snapper (path_pipeline): with linewidth 0 the snap value is
        // 0, so snapped coordinates are whole pixels.  Under SnapMode::Auto
        // it only snaps rectilinear paths.
        if gc.snap_mode != SnapMode::False {
            if gc.snap_mode == SnapMode::Auto
                && pts.windows(2).any(|w| (w[0].0 - w[1].0).abs() >= 1e-4 && (w[0].1 - w[1].1).abs() >= 1e-4)
            {
                return false;
            }
            for p in &mut pts {
                p.0 = (p.0 + 0.5).floor();
                p.1 = (p.1 + 0.5).floor();
            }
        }
        // Four corners in order (repeated points and the closing repeat
        // removed), each step axis-aligned.
        pts.dedup();
        if pts.len() > 1 && pts.first() == pts.last() {
            pts.pop();
        }
        if pts.len() != 4 {
            return false;
        }
        for k in 0..4 {
            let (a, b) = (pts[k], pts[(k + 1) % 4]);
            if a.0 != b.0 && a.1 != b.1 {
                return false;
            }
            if a.0.fract() != 0.0 || a.1.fract() != 0.0 {
                return false;
            }
        }
        let x0 = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min) as i32;
        let x1 = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) as i32;
        let y0 = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min) as i32;
        let y1 = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max) as i32;
        if x1 <= x0 || y1 <= y0 {
            return false; // degenerate: let the rasterizer decide
        }
        // All four corners, each once: axis-aligned steps alone also
        // admit a degenerate spike through three corners (out along
        // one edge and back, then up another), which fills nothing.
        let corners = [
            (x0 as f64, y0 as f64),
            (x0 as f64, y1 as f64),
            (x1 as f64, y0 as f64),
            (x1 as f64, y1 as f64),
        ];
        if !corners.iter().all(|c| pts.contains(c)) {
            return false;
        }
        let clip = self.clip_buffer_rect(gc.cliprect);
        let (fx0, fy0) = (x0.max(clip.0), y0.max(clip.1));
        let (fx1, fy1) = (x1.min(clip.2), y1.min(clip.3));
        if fx1 <= fx0 || fy1 <= fy0 {
            return true; // clipped away entirely
        }
        if let Some((ux0, uy0, ux1, uy1, uc)) = self.uniform {
            if uc == fc && fx0 >= ux0 && fy0 >= uy0 && fx1 <= ux1 && fy1 <= uy1 {
                // Already this colour (with a deferred clear of this
                // colour, the flush or an absorbing fill still produces
                // it everywhere, this rectangle included).
                return true;
            }
        }
        if self.pending_clear.is_some() {
            if fx0 == 0 && fy0 == 0 && fx1 == self.width as i32 && fy1 == self.height as i32 {
                // The fill covers the whole canvas opaquely: it absorbs
                // the deferred clear.
                self.pending_clear = None;
            } else {
                self.flush_clear();
            }
        }
        self.pixf.fill_rect(fx0, fy0, fx1, fy1, &fc);
        self.uniform = Some((fx0, fy0, fx1, fy1, fc));
        true
    }

    /// The transform `draw_path` applies to the vertices of its path.
    fn path_trans(trans: &TransAffine, height: u32) -> TransAffine {
        let mut trans = *trans;
        trans.multiply(&TransAffine::scaling(1.0, -1.0));
        trans.multiply(&TransAffine::translation(0.0, height as f64));
        trans
    }

    /// The first half of `draw_markers`: the marker rasterized by *ras*
    /// into scanlines that `stamp_points` renders at each point.
    #[allow(clippy::too_many_arguments)]
    fn marker_stamp(
        ras: &mut RasterizerScanlineAa,
        gc: &Gc,
        marker_path: &MplPath,
        marker_trans: &TransAffine,
        face: Option<Rgba>,
        dpi: f64,
        width: u32,
        height: u32,
    ) -> MarkerStamp {
        let points_to_pixels = |points: f64| points * dpi / 72.0;
        // Deal with the difference in y-axis direction
        let mut marker_trans = *marker_trans;
        marker_trans.multiply(&TransAffine::scaling(1.0, -1.0));

        let mpt = ConvTransform::new(marker_path.iter(), marker_trans);
        let mpnr = PathNanRemover::new(mpt, true, marker_path.has_codes());
        let mut marker_path_snapped =
            PathSnapper::new(mpnr, gc.snap_mode, marker_path.total_vertices(), points_to_pixels(gc.linewidth));
        if !marker_path_snapped.is_snapping() {
            // If the path snapper isn't in effect, at least make sure the marker
            // at (0, 0) is in the center of a pixel.  This, importantly, makes
            // the circle markers look centered around the point they refer to.
            marker_path_snapped.source.source.trans.multiply(&TransAffine::translation(0.5, 0.5));
        }
        let mut marker_path_curve = ConvCurve::new(marker_path_snapped);

        let face = match face {
            Some(f) if f.a != 0.0 => Some(f.to_rgba8()),
            _ => None,
        };

        // maxim's suggestions for cached scanlines
        let mut scanlines = ScanlineStorage::default();
        ras.reset();
        ras.reset_clipping();
        let mut marker_size = RectI::new(0x7FFFFFFF, 0x7FFFFFFF, -0x7FFFFFFF, -0x7FFFFFFF);

        let mut sl = ScanlineP8::new();
        let mut fill = None;
        if let Some(fc) = face {
            ras.add_path(&mut marker_path_curve);
            render_scanlines_to_storage(ras, &mut sl, &mut scanlines);
            fill = Some((scanlines.clone(), fc));
            marker_size = RectI::new(scanlines.min_x, scanlines.min_y, scanlines.max_x, scanlines.max_y);
        }

        {
            let mut stroke = conv_stroke(&mut marker_path_curve);
            stroke.generator.width(points_to_pixels(gc.linewidth));
            stroke.generator.line_cap(gc.cap);
            stroke.generator.line_join(gc.join);
            stroke.generator.miter_limit(points_to_pixels(gc.linewidth));
            ras.reset();
            ras.add_path(&mut stroke);
        }
        render_scanlines_to_storage(ras, &mut sl, &mut scanlines);
        let stroke = scanlines;
        marker_size = RectI::new(
            marker_size.x1.min(stroke.min_x),
            marker_size.y1.min(stroke.min_y),
            marker_size.x2.max(stroke.max_x),
            marker_size.y2.max(stroke.max_y),
        );

        let clipping_rect = RectD::new(
            -1.0 - marker_size.x2 as f64,
            -1.0 - marker_size.y2 as f64,
            1.0 + width as f64 - marker_size.x1 as f64,
            1.0 + height as f64 - marker_size.y1 as f64,
        );
        let mut rows = (i32::MAX, i32::MIN);
        for st in fill.iter().map(|f| &f.0).chain([&stroke]) {
            for sl in &st.scanlines {
                rows = (rows.0.min(sl.y), rows.1.max(sl.y));
            }
        }
        MarkerStamp { fill, stroke, edge: gc.color.to_rgba8(), clipping_rect, rows }
    }

    /// The transform `draw_markers` applies to the points of its path.
    fn marker_points_trans(trans: &TransAffine, height: u32) -> TransAffine {
        let mut trans = *trans;
        trans.multiply(&TransAffine::scaling(1.0, -1.0));
        trans.multiply(&TransAffine::translation(0.5, height as f64 + 0.5));
        trans
    }

    /// The second half of `draw_markers`: *stamp* rendered at each of
    /// *points* (already in the coordinates of `marker_points_trans`).
    fn stamp_points<V: VertexSource, P: PixFmt>(stamp: &MarkerStamp, points: V, npoints: usize, rb: &mut RendererBase<P>) {
        Self::stamp_positions(stamp, points, npoints, |dx, dy| stamp.render(dx, dy, rb));
    }

    /// `position(dx, dy)` for each place `stamp_points` renders *stamp* at.
    fn stamp_positions<V: VertexSource>(stamp: &MarkerStamp, points: V, npoints: usize, mut position: impl FnMut(i32, i32)) {
        let pnr = PathNanRemover::new(points, false, false);
        let psn = PathSnapper::new(pnr, SnapMode::False, npoints, 0.0);
        let mut path_curve = ConvCurve::new(psn);
        path_curve.rewind(0);
        let (mut x, mut y) = (0.0, 0.0);
        while path_curve.vertex(&mut x, &mut y) != PATH_CMD_STOP {
            if !(x.is_finite() && y.is_finite()) {
                continue;
            }
            // These values are correctly snapped above -- so we don't want
            // to round here, we really only want to truncate
            x = x.floor();
            y = y.floor();
            // Cull points outside the boundary of the image.
            if !stamp.clipping_rect.hit_test(x, y) {
                continue;
            }
            position(iround(x), iround(y));
        }
    }

    /// `draw_markers`.
    pub fn draw_markers(
        &mut self,
        gc: &Gc,
        marker_path: &MplPath,
        marker_trans: &TransAffine,
        path: &MplPath,
        trans: &TransAffine,
        face: Option<Rgba>,
    ) {
        self.flush_clear();
        self.uniform = None;
        let stamp = Self::marker_stamp(&mut self.ras, gc, marker_path, marker_trans, face, self.dpi, self.width, self.height);
        let points = ConvTransform::new(path.iter(), Self::marker_points_trans(trans, self.height));

        self.ras.reset_clipping();
        let has_clippath = self.render_clippath(&gc.clippath, gc.snap_mode);

        let (w, h) = (self.width, self.height);
        if has_clippath {
            let mask = self.alpha_mask.as_ref().unwrap();
            let pfa = PixfmtAmaskAdaptor::new(&mut self.pixf, mask);
            // A fresh renderer_base over the adaptor: the clip box set on the
            // shared renderer_base does not apply here (as in matplotlib).
            let mut rb = RendererBase::new(pfa);
            Self::stamp_points(&stamp, points, path.total_vertices(), &mut rb);
        } else {
            let mut rb = RendererBase::new(&mut self.pixf);
            Self::set_clipbox_rb(&mut rb, gc.cliprect_d(), w, h);
            Self::stamp_points(&stamp, points, path.total_vertices(), &mut rb);
        }

        self.ras.reset_clipping();
    }

    /// `draw_text_image` for angle == 0: blend a gray8 coverage image whose
    /// bottom-left corner is at (x, y) (y measured from the top).
    pub fn draw_text_image(&mut self, gc: &Gc, image: &[u8], img_w: usize, img_h: usize, x: i32, y: i32) {
        self.flush_clear();
        self.uniform = None;
        self.ras.reset_clipping();
        let deltay = y - img_h as i32;
        let mut text = RectI::new(x, deltay, x + img_w as i32, y);
        let fig = RectI::new(0, 0, self.width as i32, self.height as i32);
        text.clip(&fig);

        if let Some([cx1, cy1, cx2, cy2]) = gc.cliprect {
            if cx1 != 0.0 || cy1 != 0.0 || cx2 != 0.0 || cy2 != 0.0 {
                let clip = RectI::new(
                    mpl_round_to_int(cx1),
                    mpl_round_to_int(self.height as f64 - cy2),
                    mpl_round_to_int(cx2),
                    mpl_round_to_int(self.height as f64 - cy1),
                );
                text.clip(&clip);
            }
        }

        if text.x2 > text.x1 {
            let deltax = text.x2 - text.x1;
            let deltax2 = text.x1 - x;
            let c = gc.color.to_rgba8();
            for yi in text.y1..text.y2 {
                let row = (yi - deltay) as usize * img_w + deltax2 as usize;
                self.pixf.blend_solid_hspan(text.x1, yi, deltax as u32, &c, &image[row..row + deltax as usize]);
            }
        }
    }

    /// `draw_image`: blend an RGBA image at display position (x, y) of its
    /// bottom-left corner.  The array is passed exactly as matplotlib passes
    /// it (Agg attaches it with a negative stride).  Clip paths are not yet
    /// supported for images (they use the plain clip box).
    pub fn draw_image(&mut self, gc: &Gc, x: f64, y: f64, image: &[u8], img_w: usize, img_h: usize) {
        self.flush_clear();
        self.uniform = None;
        let x = mpl_round(x);
        let y = mpl_round(y);
        // (the Python wrapper sets gc.alpha to 1)
        let alpha = 1.0f64;
        let (w, h) = (self.width, self.height);
        let cliprect = gc.cliprect_d();
        self.ras.reset_clipping();
        Self::set_clipbox_ras(&mut self.ras, cliprect, w, h);
        let has_clippath = self.render_clippath(&gc.clippath, gc.snap_mode);
        let x0 = x as i32;
        let y0 = (h as f64 - (y + img_h as f64)) as i32;
        if has_clippath {
            // the image rectangle, rendered through the clip mask with a
            // nearest-neighbour image span (an integer translation)
            let mut rect = crate::agg::basics::PathStorage::new();
            let (iw, ih) = (img_w as f64, img_h as f64);
            for (k, (px, py)) in [(0.0, 0.0), (iw, 0.0), (iw, ih), (0.0, ih), (0.0, 0.0)].into_iter().enumerate() {
                let (px, py) = (px + x0 as f64, py + y0 as f64);
                if k == 0 {
                    rect.move_to(px, py);
                } else {
                    rect.line_to(px, py);
                }
            }
            self.ras.add_path(&mut rect);
            let mut gen = ImageNnSpan { img: image, w: img_w as i32, h: img_h as i32, tx: x0, ty: y0 };
            let mask = self.alpha_mask.as_ref().unwrap();
            let pfa = PixfmtAmaskAdaptor::new(&mut self.pixf, mask);
            let mut rb = RendererBase::new(pfa);
            let mut sl = ScanlineU8::new(None);
            render_scanlines_aa(&mut self.ras, &mut sl, &mut rb, &mut gen);
        } else {
            let cover = (alpha * 255.0) as u8;
            let mut rb = RendererBase::new(&mut self.pixf);
            Self::set_clipbox_rb(&mut rb, cliprect, w, h);
            blend_from_rgba(&mut rb, image, img_w, img_h, x0, y0, cover);
        }
    }

    /// `draw_path_collection` / `_draw_path_collection_generic`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_path_collection(
        &mut self,
        gc: &Gc,
        master_transform: &TransAffine,
        paths: &[MplPath],
        transforms: &[TransAffine],
        offsets: &[[f64; 2]],
        offset_trans: &TransAffine,
        facecolors: &[Rgba],
        edgecolors: &[Rgba],
        linewidths: &[f64],
        linestyles: &[Dashes],
        antialiaseds: &[bool],
        check_snap: bool,
        has_codes: bool,
        hatchcolors: &[Rgba],
    ) {
        self.draw_path_list(
            gc, master_transform, paths, transforms, offsets, offset_trans, facecolors, edgecolors, linewidths,
            linestyles, antialiaseds, check_snap, has_codes, hatchcolors,
        )
    }

    /// Snapped, axis-aligned cells have integer boundaries and full coverage
    /// inside each rectangle. Validate the whole grid before painting anything
    /// so that curvilinear meshes can still use the general path rasterizer.
    pub fn draw_rectilinear_mesh(
        &mut self,
        gc: &Gc,
        mut trans: TransAffine,
        mesh: &QuadMesh<'_>,
        color: impl Fn(usize) -> Rgba,
    ) -> bool {
        if gc.snap_mode == SnapMode::False || gc.clippath.is_some() || gc.hatch.is_some()
            || gc.sketch.is_some() || trans.shx != 0.0 || trans.shy != 0.0
            || mesh.width == 0 || mesh.height == 0
        {
            return false;
        }
        let (w, h) = (self.width as f64, self.height as f64);
        let snap = |v: f64| (v + 0.5).floor();
        let (mut left, mut top, mut right, mut bottom) = (0.0, 0.0, w, h);
        if let Some([x0, y0, x1, y1]) = gc.cliprect.filter(|r| *r != [0.0; 4]) {
            left = snap(x0).max(0.0);
            right = snap(x1).min(w);
            top = snap(h - y1).max(0.0);
            bottom = snap(h - y0).min(h);
            if left >= right || top >= bottom {
                return false;
            }
        }
        trans.multiply(&TransAffine::scaling(1.0, -1.0));
        trans.multiply(&TransAffine::translation(0.0, h));
        let first = &mesh.coords[..2 * (mesh.width + 1)];
        let mut xs = Vec::with_capacity(mesh.width + 1);
        let mut ys = Vec::with_capacity(mesh.height + 1);
        for p in first.chunks_exact(2) {
            let x = p[0] * trans.sx + trans.tx;
            if !x.is_finite() {
                return false;
            }
            xs.push(snap(x).clamp(left, right) as i32);
        }
        for row in mesh.coords.chunks_exact(2 * mesh.cols).take(mesh.height + 1) {
            let y = row[1] * trans.sy + trans.ty;
            if !y.is_finite() || row.chunks_exact(2).zip(first.chunks_exact(2))
                .any(|(p, q)| p[0] != q[0] || p[1] != row[1])
            {
                return false;
            }
            ys.push(snap(y).clamp(top, bottom) as i32);
        }
        // Preserve painter order, including overlapping and reversed cells.
        // (0.1.0 mesh path: flush a deferred clear and invalidate the
        // uniform-rectangle tracking, like every other mutating entry
        // point.)
        self.flush_clear();
        self.uniform = None;
        for (j, yy) in ys.windows(2).enumerate() {
            if yy[0] == yy[1] {
                continue;
            }
            for (i, xx) in xs.windows(2).enumerate() {
                if xx[0] == xx[1] {
                    continue;
                }
                let c = color(j * mesh.width + i).to_rgba8();
                for y in yy[0].min(yy[1])..yy[0].max(yy[1]) {
                    self.pixf.blend_hline(xx[0].min(xx[1]), y, xx[0].abs_diff(xx[1]), &c, 255);
                }
            }
        }
        true
    }

    /// `draw_path_collection` of the paths of a `PathList`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_path_list<L: PathList + ?Sized>(
        &mut self,
        gc: &Gc,
        master_transform: &TransAffine,
        paths: &L,
        transforms: &[TransAffine],
        offsets: &[[f64; 2]],
        offset_trans: &TransAffine,
        facecolors: &[Rgba],
        edgecolors: &[Rgba],
        linewidths: &[f64],
        linestyles: &[Dashes],
        antialiaseds: &[bool],
        check_snap: bool,
        has_codes: bool,
        hatchcolors: &[Rgba],
    ) {
        self.flush_clear();
        self.uniform = None;
        let npaths = paths.len();
        let noffsets = offsets.len();
        let n = npaths.max(noffsets);
        let ntransforms = transforms.len();
        let nfacecolors = facecolors.len();
        let nedgecolors = edgecolors.len();
        let nlinewidths = linewidths.len();
        let nlinestyles = linestyles.len().min(n);
        let naa = antialiaseds.len();
        let nhatchcolors = hatchcolors.len();

        if (nfacecolors == 0 && nedgecolors == 0 && nhatchcolors == 0) || npaths == 0 {
            return;
        }

        // Handle any clipping globally
        self.ras.reset_clipping();
        Self::set_clipbox_ras(&mut self.ras, gc.cliprect_d(), self.width, self.height);
        let has_clippath = self.render_clippath(&gc.clippath, gc.snap_mode);

        // Set some defaults, assuming no face or edge
        let mut gc = gc.clone();
        gc.linewidth = 0.0;
        let mut face = Face::None;
        let has_hatch = gc.hatch.as_ref().map(|h| h.path.total_vertices() != 0).unwrap_or(false);
        let do_clip = nfacecolors == 0 && !has_hatch;

        if !has_clippath && !has_hatch && gc.sketch.is_none() && n >= PARALLEL_MIN_PATHS {
            let threads = collection_threads();
            if threads > 1 {
                let c = Collection {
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
                    check_snap,
                    has_codes,
                    do_clip,
                };
                self.draw_path_collection_parallel(&gc, &c, n, threads);
                return;
            }
        }

        for i in 0..n {
            let path = paths.path(i % npaths);
            let mut trans = if ntransforms > 0 {
                let mut t = transforms[i % ntransforms];
                t.multiply(master_transform);
                t
            } else {
                *master_transform
            };

            if noffsets > 0 {
                let mut xo = offsets[i % noffsets][0];
                let mut yo = offsets[i % noffsets][1];
                offset_trans.transform(&mut xo, &mut yo);
                trans.multiply(&TransAffine::translation(xo, yo));
            }

            // These transformations must be done post-offsets
            trans.multiply(&TransAffine::scaling(1.0, -1.0));
            trans.multiply(&TransAffine::translation(0.0, self.height as f64));

            if nfacecolors > 0 {
                face = Face::Some(facecolors[i % nfacecolors].to_rgba8());
            }

            if nedgecolors > 0 {
                gc.color = edgecolors[i % nedgecolors];
                gc.linewidth = if nlinewidths > 0 { linewidths[i % nlinewidths] } else { 1.0 };
                if nlinestyles > 0 {
                    gc.dashes = linestyles[i % nlinestyles].clone();
                }
            }

            if nhatchcolors > 0 {
                if let Some(h) = gc.hatch.as_mut() {
                    h.color = hatchcolors[i % nhatchcolors];
                }
            }

            gc.isaa = antialiaseds[i % naa];

            // Long fill_between and stackplot polygons are neither clipped
            // as lines nor auto-snapped. Feed straight, finite vertices to
            // the same rasterizer without a per-vertex conversion queue.
            if let Face::Some(fc) = face {
                if path.total_vertices() > 1024 && gc.linewidth == 0.0 && !has_hatch
                    && gc.sketch.is_none() && (!check_snap || gc.snap_mode != SnapMode::True)
                    && path.finite_polygon(&trans)
                {
                    self.ras.add_path(&mut ConvTransform::new(path.iter(), trans));
                    self.render_current(gc.isaa, has_clippath, &fc, false);
                    continue;
                }
            }
            let tpath = ConvTransform::new(path.iter(), trans);
            let nan_removed = PathNanRemover::new(tpath, true, has_codes);
            let clipped = PathClipper::new(nan_removed, do_clip, self.width as f64, self.height as f64);
            if check_snap {
                let snapped =
                    PathSnapper::new(clipped, gc.snap_mode, path.total_vertices(), self.points_to_pixels(gc.linewidth));
                if has_codes {
                    let mut curve = ConvCurve::new(snapped);
                    self.draw_with_sketch(&mut curve, has_clippath, face, &gc);
                } else {
                    let mut s = snapped;
                    self.draw_with_sketch(&mut s, has_clippath, face, &gc);
                }
            } else if has_codes {
                let mut curve = ConvCurve::new(clipped);
                self.draw_with_sketch(&mut curve, has_clippath, face, &gc);
            } else {
                let mut c = clipped;
                self.draw_with_sketch(&mut c, has_clippath, face, &gc);
            }
        }
    }

    /// `draw_gouraud_triangles(gc, points, colors, trans)`.
    pub fn draw_gouraud_triangles(&mut self, gc: &Gc, points: &[[[f64; 2]; 3]], colors: &[[[f64; 4]; 3]], trans: &TransAffine) {
        self.flush_clear();
        self.uniform = None;
        self.ras.reset_clipping();
        Self::set_clipbox_ras(&mut self.ras, gc.cliprect_d(), self.width, self.height);
        let has_clippath = self.render_clippath(&gc.clippath, gc.snap_mode);
        for (p, c) in points.iter().zip(colors) {
            self.draw_gouraud_triangle(p, c, trans, has_clippath);
        }
    }

    fn draw_gouraud_triangle(&mut self, points: &[[f64; 2]; 3], colors: &[[f64; 4]; 3], trans: &TransAffine, has_clippath: bool) {
        let mut trans = *trans;
        trans.multiply(&TransAffine::scaling(1.0, -1.0));
        trans.multiply(&TransAffine::translation(0.0, self.height as f64));
        let mut tp = [[0.0; 2]; 3];
        for (t, p) in tp.iter_mut().zip(points) {
            let (mut x, mut y) = (p[0], p[1]);
            trans.transform(&mut x, &mut y);
            if x.is_nan() || y.is_nan() {
                return;
            }
            *t = [x, y];
        }
        let col = |c: &[f64; 4]| Rgba::new(c[0], c[1], c[2], c[3]).to_rgba8();
        let mut gen = crate::agg::span_gouraud::SpanGouraudRgba::new(
            col(&colors[0]),
            col(&colors[1]),
            col(&colors[2]),
            tp[0][0],
            tp[0][1],
            tp[1][0],
            tp[1][1],
            tp[2][0],
            tp[2][1],
            0.5,
        );
        self.ras.add_path(&mut gen);
        if has_clippath {
            let mask = self.alpha_mask.as_ref().unwrap();
            let pfa = PixfmtAmaskAdaptor::new(&mut self.pixf, mask);
            let mut rb = RendererBase::new(pfa);
            let mut sl = ScanlineU8::new(None);
            render_scanlines_aa(&mut self.ras, &mut sl, &mut rb, &mut gen);
        } else {
            let mut rb = RendererBase::new(&mut self.pixf);
            let mut sl = ScanlineP8::new();
            render_scanlines_aa(&mut self.ras, &mut sl, &mut rb, &mut gen);
        }
    }

    fn draw_with_sketch<V: VertexSource>(&mut self, path: &mut V, has_clippath: bool, face: Face, gc: &Gc) {
        match gc.sketch {
            Some((scale, length, randomness)) => {
                let mut sketch = Sketch::new(path, scale, length, randomness);
                self.draw_path_inner(&mut sketch, has_clippath, face, gc);
            }
            None => self.draw_path_inner(path, has_clippath, face, gc),
        }
    }
}

/// `span_image_filter_rgba_nn` over an `image_accessor_clip` (transparent
/// outside) of an image attached with a negative stride, for the integer
/// translation (tx, ty) `draw_image` uses.
struct ImageNnSpan<'a> {
    img: &'a [u8],
    w: i32,
    h: i32,
    tx: i32,
    ty: i32,
}

impl SpanGenerator for ImageNnSpan<'_> {
    fn generate(&mut self, span: &mut [Rgba8], x: i32, y: i32) {
        let sy = y - self.ty;
        for (i, s) in span.iter_mut().enumerate() {
            let sx = x + i as i32 - self.tx;
            *s = if sx >= 0 && sx < self.w && sy >= 0 && sy < self.h {
                let o = (((self.h - 1 - sy) * self.w + sx) * 4) as usize;
                Rgba8::new(self.img[o], self.img[o + 1], self.img[o + 2], self.img[o + 3])
            } else {
                Rgba8::new(0, 0, 0, 0)
            };
        }
    }
}

/// Span generator replicating `span_pattern_rgba` over an
/// `image_accessor_wrap<wrap_mode_repeat_auto_pow2>` source.
struct PatternSpan<'a> {
    img: &'a PixfmtRgba32,
}

impl<'a> SpanGenerator for PatternSpan<'a> {
    fn generate(&mut self, span: &mut [Rgba8], x: i32, y: i32) {
        let w = self.img.width as i32;
        let h = self.img.height as i32;
        let wrap = |v: i32, size: i32| -> i32 {
            // wrap_mode_repeat_auto_pow2
            if size & (size - 1) == 0 {
                v & (size - 1)
            } else {
                // wrap_mode_repeat: m_add = size * (0x3FFFFFFF / size)
                let add = size * (0x3FFFFFFF / size);
                ((v as u32).wrapping_add(add as u32) % size as u32) as i32
            }
        };
        let yy = wrap(y, h);
        let mut xx = x;
        for s in span.iter_mut() {
            let px = wrap(xx, w);
            *s = self.img.pixel(px, yy);
            xx += 1;
        }
    }
}

/// `renderer_base::blend_from(pixfmt, nullptr, dx, dy, cover)` for an RGBA
/// source image.
fn blend_from_rgba<P: PixFmt>(
    rb: &mut RendererBase<P>,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dx: i32,
    dy: i32,
    cover: u8,
) {
    // rect_i rsrc(0, 0, src.width(), src.height()); rdst(dx, dy, ...)
    let mut rsrc = RectI::new(0, 0, src_w as i32, src_h as i32);
    let mut rdst = RectI::new(rsrc.x1 + dx, rsrc.y1 + dy, rsrc.x2 + dx, rsrc.y2 + dy);
    // clip_rect_area(rdst, rsrc, src.width(), src.height())
    let cb = RectI::new(rb.xmin(), rb.ymin(), rb.xmax() + 1, rb.ymax() + 1);
    if rsrc.x1 < 0 {
        rdst.x1 -= rsrc.x1;
        rsrc.x1 = 0;
    }
    if rsrc.y1 < 0 {
        rdst.y1 -= rsrc.y1;
        rsrc.y1 = 0;
    }
    if rsrc.x2 > src_w as i32 {
        rsrc.x2 = src_w as i32;
    }
    if rsrc.y2 > src_h as i32 {
        rsrc.y2 = src_h as i32;
    }
    if rdst.x1 < cb.x1 {
        rsrc.x1 += cb.x1 - rdst.x1;
        rdst.x1 = cb.x1;
    }
    if rdst.y1 < cb.y1 {
        rsrc.y1 += cb.y1 - rdst.y1;
        rdst.y1 = cb.y1;
    }
    if rdst.x2 > cb.x2 {
        rdst.x2 = cb.x2;
    }
    if rdst.y2 > cb.y2 {
        rdst.y2 = cb.y2;
    }
    let width = (rdst.x2 - rdst.x1).min(rsrc.x2 - rsrc.x1);
    let height = (rdst.y2 - rdst.y1).min(rsrc.y2 - rsrc.y1);
    if width <= 0 || height <= 0 {
        return;
    }
    let mut colors = vec![Rgba8::default(); width as usize];
    for row in 0..height {
        // matplotlib attaches the image with a negative stride, so row 0 of
        // the Agg rendering buffer is the last row of the array.
        let sy = src_h - 1 - (rsrc.y1 + row) as usize;
        let ty = rdst.y1 + row;
        for (i, c) in colors.iter_mut().enumerate() {
            let o = (sy * src_w + rsrc.x1 as usize + i) * 4;
            *c = Rgba8::new(src[o], src[o + 1], src[o + 2], src[o + 3]);
        }
        rb.ren.blend_color_hspan(rdst.x1, ty, width as u32, &colors, None, cover);
    }
}

/// The converters `draw_path` passes its path through.
type PathPipeline<V> = ConvCurve<PathSimplifier<PathSnapper<PathClipper<PathNanRemover<ConvTransform<V>>>>>>;

/// The converters of `draw_path` for the path *source* (with *trans*
/// already as `RendererAgg::path_trans` gives it); *clip* tells whether the
/// path has neither face nor hatch.
#[allow(clippy::too_many_arguments)]
fn path_pipeline<V: VertexSource>(
    source: V,
    total_vertices: usize,
    has_codes: bool,
    should_simplify: bool,
    simplify_threshold: f64,
    trans: TransAffine,
    clip: bool,
    gc: &Gc,
    dpi: f64,
    width: u32,
    height: u32,
) -> PathPipeline<V> {
    let simplify = should_simplify && clip;
    let mut snapping_linewidth = gc.linewidth * dpi / 72.0;
    if gc.color.a == 0.0 {
        snapping_linewidth = 0.0;
    }
    let tpath = ConvTransform::new(source, trans);
    let nan_removed = PathNanRemover::new(tpath, true, has_codes);
    let clipped = PathClipper::new(nan_removed, clip, width as f64, height as f64);
    let snapped = PathSnapper::new(clipped, gc.snap_mode, total_vertices, snapping_linewidth);
    let simplified = PathSimplifier::new(snapped, simplify, simplify_threshold);
    ConvCurve::new(simplified)
}

/// A marker rasterized as `draw_markers` does, to be rendered at points.
pub struct MarkerStamp {
    fill: Option<(ScanlineStorage, Rgba8)>,
    stroke: ScanlineStorage,
    edge: Rgba8,
    clipping_rect: RectD,
    /// the first and last rows of the marker rendered at (0, 0)
    rows: (i32, i32),
}

impl MarkerStamp {
    /// Render the marker at (dx, dy).
    fn render<P: PixFmt>(&self, dx: i32, dy: i32, rb: &mut RendererBase<P>) {
        if let Some((fb, fc)) = &self.fill {
            render_storage_aa_solid(fb, dx, dy, rb, fc);
        }
        render_storage_aa_solid(&self.stroke, dx, dy, rb, &self.edge);
    }

    /// The first and last rows of the marker rendered at (0, 0).
    fn rows(&self) -> (i32, i32) {
        self.rows
    }

    /// The buffer bounds (min_x, min_y, max_x, max_y, inclusive) of the
    /// marker rendered at (0, 0); empty when min > max.
    pub fn bounds(&self) -> (i32, i32, i32, i32) {
        let mut b = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for st in self.fill.iter().map(|f| &f.0).chain([&self.stroke]) {
            if !st.scanlines.is_empty() {
                b.0 = b.0.min(st.min_x);
                b.1 = b.1.min(st.min_y);
                b.2 = b.2.max(st.max_x);
                b.3 = b.3.max(st.max_y);
            }
        }
        b
    }
}

/// A `draw_path(gc, path, trans, face)` call of `draw_artists`, with the
/// path given by its vertices and codes.
pub struct PathOp<'a> {
    pub gc: &'a Gc,
    pub verts: &'a [[f64; 2]],
    pub codes: Option<&'a [u8]>,
    pub should_simplify: bool,
    pub simplify_threshold: f64,
    pub trans: &'a TransAffine,
    pub face: Option<Rgba>,
}

impl PathOp<'_> {
    /// A borderless bar narrower than a pixel often snaps to a single
    /// column (or row). Only skip it if both boundaries round identically.
    fn collapsed_bar(&self, height: u32) -> bool {
        if self.gc.linewidth != 0.0 || self.gc.snap_mode == SnapMode::False
            || self.trans.shx != 0.0 || self.trans.shy != 0.0
            || self.verts != [[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]]
            || self.codes != Some(&[1, 2, 2, 2, 79])
        {
            return false;
        }
        let t = RendererAgg::path_trans(self.trans, height);
        let same = |origin: f64, span: f64| (origin + 0.5).floor() == (span + origin + 0.5).floor();
        same(t.tx, t.sx) || same(t.ty, t.sy)
    }
}

/// A `draw_markers` call of `draw_artists`: the marker *stamp* (of
/// `prepare_markers`, for a graphics context with the clip rectangle
/// *cliprect*) at each of *points*.
pub struct MarkersOp<'a> {
    pub stamp: &'a MarkerStamp,
    pub cliprect: Option<[f64; 4]>,
    pub points: &'a [[f64; 2]],
    pub trans: &'a TransAffine,
}

/// What one artist of `draw_artists` draws: a path, then markers.
#[derive(Default)]
pub struct ArtistOp<'a> {
    pub path: Option<PathOp<'a>>,
    pub markers: Option<MarkersOp<'a>>,
}

/// The artists of a `draw_artists` call.
pub trait ArtistOps: Sync {
    fn len(&self) -> usize;
    fn get(&self, i: usize) -> ArtistOp<'_>;
}

impl RendererAgg {
    /// Whether `draw_artists` can draw with the graphics context *gc*
    /// (it implements neither clip paths, hatches nor sketches).
    pub fn can_batch(gc: &Gc) -> bool {
        !gc.clippath.as_ref().is_some_and(|cp| cp.path.total_vertices() != 0)
            && !gc.hatch.as_ref().is_some_and(|h| h.path.total_vertices() != 0)
            && gc.sketch.is_none()
    }

    /// The marker of a `draw_markers(gc, marker_path, marker_trans, ..., face)`
    /// call, for a `MarkersOp`.
    pub fn prepare_markers(&self, gc: &Gc, marker_path: &MplPath, marker_trans: &TransAffine, face: Option<Rgba>) -> MarkerStamp {
        let mut ras = RasterizerScanlineAa::new();
        Self::marker_stamp(&mut ras, gc, marker_path, marker_trans, face, self.dpi, self.width, self.height)
    }

    /// For each artist of *ops*, in order: `draw_path` of its path, then
    /// `draw_markers` of its markers.  Many artists are rasterized and
    /// rendered on several threads (see `draw_artists_parallel`); the image
    /// is the same as when drawing them one after the other.
    pub fn draw_artists(&mut self, ops: &dyn ArtistOps) {
        self.flush_clear();
        self.uniform = None;
        let n = ops.len();
        let threads = if n >= PARALLEL_MIN_PATHS { collection_threads() } else { 1 };
        if threads > 1 {
            return self.draw_artists_parallel(ops, threads);
        }
        let (w, h, dpi) = (self.width, self.height, self.dpi);
        let mut worker = PathWorker::new();
        let mut out = RecordedArtist::default();
        let mut rb = RendererBase::new(&mut self.pixf);
        for i in 0..n {
            let op = ops.get(i);
            out.record(&mut worker, &op, w, h, dpi);
            out.render(&op, &mut rb, 0, h as i32, w, h);
        }
    }

    /// `draw_artists` on *threads* threads (this one included), in rounds of
    /// consecutive artists.  In a round, the threads first rasterize the
    /// artists, chunk by chunk, into buffers; then they render the recorded
    /// scanlines band by band: a band (some rows of the image) is rendered by
    /// one thread, artist after artist, so every pixel gets the artists in
    /// order.
    fn draw_artists_parallel(&mut self, ops: &dyn ArtistOps, threads: usize) {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Mutex, RwLock};
        /// The artists a thread takes at a time.
        const CHUNK: usize = 32;
        /// Chunks per thread in a round: small rounds keep the recorded
        /// scanlines in cache.
        const PER_THREAD: usize = 4;
        /// Bands per thread (at least `MIN_BAND_ROWS` rows high): several, so
        /// that the threads share the work when few rows have most of it.
        const BANDS_PER_THREAD: usize = 6;
        const MIN_BAND_ROWS: usize = 16;
        let n = ops.len();
        let (w, h, dpi) = (self.width, self.height, self.dpi);
        let round = CHUNK * PER_THREAD * threads;
        let nrounds = n.div_ceil(round);
        /// The artists of a chunk and the rows each covers, and the rows
        /// they cover together.
        #[derive(Default)]
        struct Chunk {
            artists: Vec<RecordedArtist>,
            rows: Vec<(i32, i32)>,
            all_rows: (i32, i32),
        }
        let chunks: Vec<RwLock<Chunk>> = (0..PER_THREAD * threads).map(|_| RwLock::default()).collect();
        let band_rows = (h as usize).div_ceil(BANDS_PER_THREAD * threads).max(MIN_BAND_ROWS);
        let bands: Vec<Mutex<PixfmtBand<'_>>> = self.pixf.bands(band_rows).into_iter().map(Mutex::new).collect();
        let barrier = SpinBarrier::new(threads);
        // what the threads take next: (round << 32) | index of a chunk / band
        let next_chunk = AtomicU64::new(0);
        let next_band = AtomicU64::new(0);
        let take = |next: &AtomicU64, r: usize, count: usize| {
            let v = next.fetch_add(1, Ordering::AcqRel);
            debug_assert_eq!(v >> 32, r as u64);
            Some((v & 0xffff_ffff) as usize).filter(|&k| k < count)
        };
        let work = |t: usize| {
            let _guard = barrier.guard();
            let mut worker = PathWorker::new();
            for r in 0..nrounds {
                let (a, b) = (r * round, ((r + 1) * round).min(n));
                let nchunks = (b - a).div_ceil(CHUNK);
                while let Some(c) = take(&next_chunk, r, nchunks) {
                    let (lo, hi) = (a + c * CHUNK, (a + (c + 1) * CHUNK).min(b));
                    let mut g = chunks[c].write().unwrap();
                    let chunk = &mut *g;
                    if chunk.artists.len() < hi - lo {
                        chunk.artists.resize_with(hi - lo, RecordedArtist::default);
                    }
                    chunk.rows.clear();
                    chunk.all_rows = (i32::MAX, i32::MIN);
                    for (j, i) in (lo..hi).enumerate() {
                        let rows = chunk.artists[j].record(&mut worker, &ops.get(i), w, h, dpi);
                        chunk.rows.push(rows);
                        chunk.all_rows = (chunk.all_rows.0.min(rows.0), chunk.all_rows.1.max(rows.1));
                    }
                }
                if t == 0 {
                    next_band.store((r as u64) << 32, Ordering::Release);
                }
                barrier.wait();
                while let Some(k) = take(&next_band, r, bands.len()) {
                    let mut band = bands[k].lock().unwrap();
                    let (y0, y1) = (band.y0, band.y1);
                    let mut rb = RendererBase::new(&mut *band);
                    for (c, chunk) in chunks[..nchunks].iter().enumerate() {
                        let chunk = chunk.read().unwrap();
                        if chunk.all_rows.0 >= y1 || chunk.all_rows.1 < y0 {
                            continue;
                        }
                        for (j, &(first, last)) in chunk.rows.iter().enumerate() {
                            if first < y1 && last >= y0 {
                                let artist = &chunk.artists[j];
                                // (the artist is only needed for its markers)
                                let op = if artist.stamps.is_empty() { ArtistOp::default() } else { ops.get(a + c * CHUNK + j) };
                                artist.render(&op, &mut rb, y0, y1, w, h);
                            }
                        }
                    }
                }
                if t == 0 {
                    next_chunk.store((r as u64 + 1) << 32, Ordering::Release);
                }
                barrier.wait();
            }
        };
        crate::pool::run(threads, work);
    }
}

/// What `draw_artists` rasterized of an artist: the scanlines of its path
/// and the positions of its markers.
#[derive(Default)]
struct RecordedArtist {
    path: RecordedPath,
    stamps: Vec<(i32, i32)>,
}

impl RecordedArtist {
    /// Rasterize the artist *op* as `draw_path` and `draw_markers` would
    /// (for graphics contexts `can_batch` accepts), in a (w, h) image.
    /// Returns the first and last rows it covers (first > last: none).
    fn record(&mut self, worker: &mut PathWorker, op: &ArtistOp<'_>, w: u32, h: u32, dpi: f64) -> (i32, i32) {
        let mut rows = (i32::MAX, i32::MIN);
        self.path.face = None;
        self.path.stroke = None;
        if let Some(p) = op.path.as_ref().filter(|p| !p.collapsed_bar(h)) {
            // (what `draw_path` does before it renders)
            let face = match p.face {
                Some(f) if f.a != 0.0 => Face::Some(f.to_rgba8()),
                _ => Face::None,
            };
            worker.ras.reset_clipping();
            RendererAgg::set_clipbox_ras(&mut worker.ras, p.gc.cliprect_d(), w, h);
            let mut curve = path_pipeline(
                SlicePath::new(p.verts, p.codes),
                p.verts.len(),
                p.codes.is_some(),
                p.should_simplify,
                p.simplify_threshold,
                RendererAgg::path_trans(p.trans, h),
                matches!(face, Face::None),
                p.gc,
                dpi,
                w,
                h,
            );
            worker.record(&mut curve, face, p.gc, dpi, &mut self.path);
            let recorded = [self.path.face.map(|_| &self.path.face_rows), self.path.stroke.map(|_| &self.path.stroke_rows)];
            for (first, last) in recorded.into_iter().flatten().filter_map(Recorded::rows) {
                rows = (rows.0.min(first), rows.1.max(last));
            }
        }
        self.stamps.clear();
        if let Some(m) = &op.markers {
            let points = ConvTransform::new(SlicePath::new(m.points, None), RendererAgg::marker_points_trans(m.trans, h));
            let stamps = &mut self.stamps;
            RendererAgg::stamp_positions(m.stamp, points, m.points.len(), |dx, dy| stamps.push((dx, dy)));
            let (top, bottom) = m.stamp.rows();
            for &(_, dy) in &self.stamps {
                rows = (rows.0.min(dy.saturating_add(top)), rows.1.max(dy.saturating_add(bottom)));
            }
        }
        rows
    }

    /// Render the rows y0..y1 of the recorded artist *op* (*rb* renders
    /// rows within these only).
    fn render<P: PixFmt>(&self, op: &ArtistOp<'_>, rb: &mut RendererBase<P>, y0: i32, y1: i32, w: u32, h: u32) {
        // (as render_current: the path was clipped by the rasterizer)
        rb.clip_box = RectI::new(0, y0.max(0), w as i32 - 1, y1.min(h as i32) - 1);
        self.path.replay_rows(rb, y0, y1);
        if let (Some(m), false) = (&op.markers, self.stamps.is_empty()) {
            RendererAgg::set_clipbox_rb(rb, m.cliprect.unwrap_or([0.0; 4]), w, h);
            rb.clip_box.y1 = rb.clip_box.y1.max(y0);
            rb.clip_box.y2 = rb.clip_box.y2.min(y1 - 1);
            if rb.clip_box.y1 > rb.clip_box.y2 {
                return;
            }
            let (top, bottom) = m.stamp.rows();
            for &(dx, dy) in &self.stamps {
                if dy.saturating_add(top) < y1 && dy.saturating_add(bottom) >= y0 {
                    m.stamp.render(dx, dy, rb);
                }
            }
        }
    }
}

/// A barrier for threads that work between its `wait`s (so they wait a short
/// time, without sleeping).
struct SpinBarrier {
    threads: usize,
    waiting: std::sync::atomic::AtomicUsize,
    generation: std::sync::atomic::AtomicUsize,
    /// a thread panicked: the others must not wait for it
    failed: std::sync::atomic::AtomicBool,
}

/// Marks its barrier as failed when its thread panics.
struct SpinBarrierGuard<'a>(&'a SpinBarrier);

impl Drop for SpinBarrierGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.failed.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

impl SpinBarrier {
    fn new(threads: usize) -> SpinBarrier {
        SpinBarrier { threads, waiting: 0.into(), generation: 0.into(), failed: false.into() }
    }

    fn guard(&self) -> SpinBarrierGuard<'_> {
        SpinBarrierGuard(self)
    }

    /// Wait until all the threads have called `wait`.
    fn wait(&self) {
        use std::sync::atomic::Ordering;
        let generation = self.generation.load(Ordering::Acquire);
        if self.waiting.fetch_add(1, Ordering::AcqRel) + 1 == self.threads {
            self.waiting.store(0, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
            return;
        }
        let mut spins = 0u32;
        while self.generation.load(Ordering::Acquire) == generation {
            if self.failed.load(Ordering::Acquire) {
                panic!("a drawing thread panicked");
            }
            spins += 1;
            if spins < 256 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Below this many paths `draw_path_collection` draws on one thread.
const PARALLEL_MIN_PATHS: usize = 256;

/// The threads of `draw_path_collection_parallel` (and of other parallel
/// loops): the available parallelism (at most 8), or `MPLRS_THREADS` (1: one
/// thread).
pub fn collection_threads() -> usize {
    crate::pool::threads()
}

/// The arguments of a `draw_path_collection` call.
struct Collection<'a, L: PathList + ?Sized> {
    master_transform: &'a TransAffine,
    paths: &'a L,
    transforms: &'a [TransAffine],
    offsets: &'a [[f64; 2]],
    offset_trans: &'a TransAffine,
    facecolors: &'a [Rgba],
    edgecolors: &'a [Rgba],
    linewidths: &'a [f64],
    linestyles: &'a [Dashes],
    antialiaseds: &'a [bool],
    check_snap: bool,
    has_codes: bool,
    do_clip: bool,
}

/// The scanlines a rasterization produced, as the renderer received them.
#[derive(Default)]
struct Recorded {
    /// (y, first span, number of spans, number of following scanlines with
    /// the same spans: see `RasterizerScanlineAa::skip_repeated_rows`)
    rows: Vec<(i32, u32, u32, u32)>,
    spans: Vec<Span>,
    covers: Vec<u8>,
}

impl Recorded {
    fn clear(&mut self) {
        self.rows.clear();
        self.spans.clear();
        self.covers.clear();
    }

    /// `render_scanlines` of *ras* with *sl*, keeping the scanlines.
    fn record<S: Scanline + ScanlineSpans>(&mut self, ras: &mut RasterizerScanlineAa, sl: &mut S) {
        self.clear();
        if ras.rewind_scanlines() {
            sl.reset(ras.min_x(), ras.max_x());
            while ras.sweep_scanline(sl) {
                let base = self.covers.len() as u32;
                self.covers.extend_from_slice(sl.covers());
                let first = self.spans.len() as u32;
                self.spans.extend(sl.spans().iter().map(|sp| Span { cover_idx: sp.cover_idx + base, ..*sp }));
                self.rows.push((sl.y(), first, self.spans.len() as u32 - first, ras.skip_repeated_rows()));
            }
        }
    }

    /// The first and last scanlines recorded.
    fn rows(&self) -> Option<(i32, i32)> {
        Some((self.rows.first()?.0, self.rows.last().map(|r| r.0 + r.3 as i32)?))
    }
}

struct RowView<'a> {
    y: i32,
    spans: &'a [Span],
    covers: &'a [u8],
}

impl ScanlineSpans for RowView<'_> {
    fn y(&self) -> i32 {
        self.y
    }
    fn spans(&self) -> &[Span] {
        self.spans
    }
    fn covers(&self) -> &[u8] {
        self.covers
    }
}

/// One path of a collection, rasterized: its face and its stroke.
#[derive(Default)]
struct RecordedPath {
    face: Option<Rgba8>,
    face_rows: Recorded,
    stroke: Option<Rgba8>,
    stroke_rows: Recorded,
    isaa: bool,
}

impl Recorded {
    /// The recorded scanlines y0..y1 (they are in order) through
    /// `render_scanline_aa_solid` (*aa*) or `render_scanline_bin_solid`.
    fn replay_rows<P: PixFmt>(&self, rb: &mut RendererBase<P>, c: &Rgba8, aa: bool, y0: i32, y1: i32) {
        let start = self.rows.partition_point(|r| r.0.saturating_add(r.3 as i32) < y0);
        for &(y, first, n, repeat) in self.rows[start..].iter().take_while(|r| r.0 < y1) {
            let spans = &self.spans[first as usize..(first + n) as usize];
            // (this scanline and the same ones that follow it)
            for y in y.max(y0)..=y.saturating_add(repeat as i32).min(y1.saturating_sub(1)) {
                let row = RowView { y, spans, covers: &self.covers };
                if aa {
                    render_scanline_aa_solid(&row, rb, c);
                } else {
                    render_scanline_bin_solid(&row, rb, c);
                }
            }
        }
    }
}

impl RecordedPath {
    /// The first and last rows the recorded face and stroke cover
    /// (first > last: none).
    fn rows(&self) -> (i32, i32) {
        let recorded = [self.face.map(|_| &self.face_rows), self.stroke.map(|_| &self.stroke_rows)];
        let mut rows = (i32::MAX, i32::MIN);
        for (first, last) in recorded.into_iter().flatten().filter_map(Recorded::rows) {
            rows = (rows.0.min(first), rows.1.max(last));
        }
        rows
    }

    /// Render the scanlines y0..y1 of the recorded face and stroke, as
    /// `render_current` renders them.
    fn replay_rows<P: PixFmt>(&self, rb: &mut RendererBase<P>, y0: i32, y1: i32) {
        if let Some(fc) = &self.face {
            self.face_rows.replay_rows(rb, fc, self.isaa, y0, y1);
        }
        if let Some(ec) = &self.stroke {
            self.stroke_rows.replay_rows(rb, ec, self.isaa, y0, y1);
        }
    }
}

impl PathWorker {
    fn new() -> PathWorker {
        PathWorker { ras: RasterizerScanlineAa::new(), sl_p8: ScanlineP8::new(), sl_bin: ScanlineBin::new() }
    }
}

/// The rasterizer and scanlines of a thread of `draw_path_collection_parallel`.
struct PathWorker {
    ras: RasterizerScanlineAa,
    sl_p8: ScanlineP8,
    sl_bin: ScanlineBin,
}

impl PathWorker {
    /// `draw_path_inner` without clip path, hatch or sketch, recording what
    /// `render_current` would render.
    fn record<V: VertexSource>(&mut self, path: &mut V, face: Face, gc: &Gc, dpi: f64, out: &mut RecordedPath) {
        let ptp = |points: f64| points * dpi / 72.0;
        out.isaa = gc.isaa;
        out.face = None;
        out.stroke = None;
        if let Face::Some(fc) = face {
            self.ras.add_path(path);
            out.face_rows.record(&mut self.ras, &mut self.sl_p8);
            out.face = Some(fc);
        }
        if gc.linewidth != 0.0 {
            let mut linewidth = ptp(gc.linewidth);
            if !gc.isaa {
                linewidth = if linewidth < 0.5 { 0.5 } else { mpl_round(linewidth) };
            }
            if gc.dashes.dashes.is_empty() {
                let mut stroke = conv_stroke(&mut *path);
                stroke.generator.width(ptp(gc.linewidth));
                stroke.generator.line_cap(gc.cap);
                stroke.generator.line_join(gc.join);
                stroke.generator.miter_limit(ptp(gc.linewidth));
                self.ras.add_path(&mut stroke);
            } else {
                let mut dash = conv_dash(&mut *path);
                gc.dashes.dash_to_stroke(&mut dash.generator, dpi, gc.isaa);
                let mut stroke = conv_stroke(dash);
                stroke.generator.line_cap(gc.cap);
                stroke.generator.line_join(gc.join);
                stroke.generator.width(linewidth);
                stroke.generator.miter_limit(ptp(gc.linewidth));
                self.ras.add_path(&mut stroke);
            }
            if gc.isaa {
                out.stroke_rows.record(&mut self.ras, &mut self.sl_p8);
            } else {
                out.stroke_rows.record(&mut self.ras, &mut self.sl_bin);
            }
            out.stroke = Some(gc.color.to_rgba8());
        }
    }
}

impl RendererAgg {
    /// `draw_path_collection` without clip path, hatch or sketch: the paths
    /// are rasterized on *threads* threads (each with a rasterizer set up as
    /// the shared one) and their scanlines rendered in order, so the image is
    /// the same as when drawing them one after the other.
    fn draw_path_collection_parallel<L: PathList + ?Sized>(&mut self, gc0: &Gc, c: &Collection<'_, L>, n: usize, threads: usize) {
        let (w, h) = (self.width, self.height);
        let (dpi, height) = (self.dpi, self.height as f64);
        let cliprect = gc0.cliprect_d();
        let npaths = c.paths.len();
        let (ntransforms, noffsets) = (c.transforms.len(), c.offsets.len());
        let (nfacecolors, nedgecolors, nlinewidths) = (c.facecolors.len(), c.edgecolors.len(), c.linewidths.len());
        let nlinestyles = c.linestyles.len().min(n);
        let naa = c.antialiaseds.len();

        // The state of the sequential loop's graphics context for path i (the
        // edge properties keep their previous values when not given).
        let gc_for = |i: usize, gc: &mut Gc| -> (Face, TransAffine) {
            let mut trans = if ntransforms > 0 {
                let mut t = c.transforms[i % ntransforms];
                t.multiply(c.master_transform);
                t
            } else {
                *c.master_transform
            };
            if noffsets > 0 {
                let mut xo = c.offsets[i % noffsets][0];
                let mut yo = c.offsets[i % noffsets][1];
                c.offset_trans.transform(&mut xo, &mut yo);
                trans.multiply(&TransAffine::translation(xo, yo));
            }
            trans.multiply(&TransAffine::scaling(1.0, -1.0));
            trans.multiply(&TransAffine::translation(0.0, height));
            let face = if nfacecolors > 0 { Face::Some(c.facecolors[i % nfacecolors].to_rgba8()) } else { Face::None };
            if nedgecolors > 0 {
                gc.color = c.edgecolors[i % nedgecolors];
                gc.linewidth = if nlinewidths > 0 { c.linewidths[i % nlinewidths] } else { 1.0 };
                if nlinestyles > 0 {
                    gc.dashes = c.linestyles[i % nlinestyles].clone();
                }
            }
            gc.isaa = c.antialiaseds[i % naa];
            (face, trans)
        };

        let rasterize = |worker: &mut PathWorker, gc: &mut Gc, i: usize, out: &mut RecordedPath| {
            let (face, trans) = gc_for(i, gc);
            let path = c.paths.path(i % npaths);
            let tpath = ConvTransform::new(path.iter(), trans);
            let nan_removed = PathNanRemover::new(tpath, true, c.has_codes);
            let clipped = PathClipper::new(nan_removed, c.do_clip, w as f64, h as f64);
            if c.check_snap {
                let snapped = PathSnapper::new(clipped, gc.snap_mode, path.total_vertices(), gc.linewidth * dpi / 72.0);
                if c.has_codes {
                    worker.record(&mut ConvCurve::new(snapped), face, gc, dpi, out);
                } else {
                    let mut s = snapped;
                    worker.record(&mut s, face, gc, dpi, out);
                }
            } else if c.has_codes {
                worker.record(&mut ConvCurve::new(clipped), face, gc, dpi, out);
            } else {
                let mut cl = clipped;
                worker.record(&mut cl, face, gc, dpi, out);
            }
        };

        let new_worker = || {
            let mut ras = RasterizerScanlineAa::new();
            ras.reset_clipping();
            Self::set_clipbox_ras(&mut ras, cliprect, w, h);
            PathWorker { ras, sl_p8: ScanlineP8::new(), sl_bin: ScanlineBin::new() }
        };

        // Rounds of consecutive paths, as in `draw_artists_parallel`: the
        // threads rasterize the paths of a round, chunk by chunk, into
        // buffers; then they render the recorded scanlines band by band.  A
        // band (some rows of the image) is rendered by one thread, path
        // after path, so every pixel gets the paths in order.
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Mutex, RwLock};
        /// The paths a thread takes at a time.
        const CHUNK: usize = 128;
        /// Chunks per thread in a round: small rounds keep the recorded
        /// scanlines in cache.
        const PER_THREAD: usize = 4;
        /// Bands per thread (at least `MIN_BAND_ROWS` rows high): several, so
        /// that the threads share the work when few rows have most of it.
        const BANDS_PER_THREAD: usize = 6;
        const MIN_BAND_ROWS: usize = 16;
        let round = CHUNK * PER_THREAD * threads;
        let nrounds = n.div_ceil(round);
        /// The paths of a chunk and the rows each covers, and the rows they
        /// cover together.
        #[derive(Default)]
        struct Chunk {
            paths: Vec<RecordedPath>,
            rows: Vec<(i32, i32)>,
            all_rows: (i32, i32),
        }
        let chunks: Vec<RwLock<Chunk>> = (0..PER_THREAD * threads).map(|_| RwLock::default()).collect();
        let band_rows = (h as usize).div_ceil(BANDS_PER_THREAD * threads).max(MIN_BAND_ROWS);
        let bands: Vec<Mutex<PixfmtBand<'_>>> = self.pixf.bands(band_rows).into_iter().map(Mutex::new).collect();
        let barrier = SpinBarrier::new(threads);
        // what the threads take next: (round << 32) | index of a chunk / band
        let next_chunk = AtomicU64::new(0);
        let next_band = AtomicU64::new(0);
        let take = |next: &AtomicU64, r: usize, count: usize| {
            let v = next.fetch_add(1, Ordering::AcqRel);
            debug_assert_eq!(v >> 32, r as u64);
            Some((v & 0xffff_ffff) as usize).filter(|&k| k < count)
        };
        let work = |t: usize| {
            let _guard = barrier.guard();
            let mut worker = new_worker();
            // (the state gc_for gives path i depends on i only)
            let mut gc = gc0.clone();
            gc.linewidth = 0.0;
            for r in 0..nrounds {
                let (a, b) = (r * round, ((r + 1) * round).min(n));
                let nchunks = (b - a).div_ceil(CHUNK);
                while let Some(c) = take(&next_chunk, r, nchunks) {
                    let (lo, hi) = (a + c * CHUNK, (a + (c + 1) * CHUNK).min(b));
                    let mut g = chunks[c].write().unwrap();
                    let chunk = &mut *g;
                    if chunk.paths.len() < hi - lo {
                        chunk.paths.resize_with(hi - lo, RecordedPath::default);
                    }
                    chunk.rows.clear();
                    chunk.all_rows = (i32::MAX, i32::MIN);
                    for (j, i) in (lo..hi).enumerate() {
                        rasterize(&mut worker, &mut gc, i, &mut chunk.paths[j]);
                        let rows = chunk.paths[j].rows();
                        chunk.rows.push(rows);
                        chunk.all_rows = (chunk.all_rows.0.min(rows.0), chunk.all_rows.1.max(rows.1));
                    }
                }
                if t == 0 {
                    next_band.store((r as u64) << 32, Ordering::Release);
                }
                barrier.wait();
                while let Some(k) = take(&next_band, r, bands.len()) {
                    let mut band = bands[k].lock().unwrap();
                    let (y0, y1) = (band.y0, band.y1);
                    let mut rb = RendererBase::new(&mut *band);
                    // (as render_current: the paths were clipped by the
                    // rasterizer; the band renders its rows only)
                    rb.clip_box = RectI::new(0, y0.max(0), w as i32 - 1, y1.min(h as i32) - 1);
                    for chunk in &chunks[..nchunks] {
                        let chunk = chunk.read().unwrap();
                        if chunk.all_rows.0 >= y1 || chunk.all_rows.1 < y0 {
                            continue;
                        }
                        for (j, &(first, last)) in chunk.rows.iter().enumerate() {
                            if first < y1 && last >= y0 {
                                chunk.paths[j].replay_rows(&mut rb, y0, y1);
                            }
                        }
                    }
                }
                if t == 0 {
                    next_chunk.store((r as u64 + 1) << 32, Ordering::Release);
                }
                barrier.wait();
            }
        };
        crate::pool::run(threads, work);
    }
}

// ---------------------------------------------------------------------------
// Cover stamps and batched axis-aligned lines (mass tick gridlines).
//
// A stamp is what one `draw_path` of a straight segment rasterizes to,
// recorded once and replayed at integer offsets.  Replaying is pixel-exact
// when the segment only moves by whole pixels (snapped gridlines, or a
// fixed fractional offset), because the rasterizer works in 1/256-pixel
// fixed point and the clip rectangle is integer-aligned: covers inside the
// clip are unchanged by expanding the clip on the axis of movement, which
// the caller does for the template, and replay clips to the real clip.
//
// Batching many stamps that share a long straight span goes further: for
// the rows (vertical lines) where every stamp's cover pattern is constant,
// each pixel column receives a known sequence of same-colour blends, in
// draw order.  The sequence is applied exactly as the sequential blends
// would be -- simulated per distinct initial pixel in the column (usually
// a handful: background, a data line), or once when a fully opaque blend
// in the sequence makes the result independent of the initial pixel.
// No alpha-compositing approximation is involved.

/// One row (repeated `repeat` times) of a [`CoverStamp`]: spans of
/// (x, per-pixel covers).
#[derive(Clone, Debug)]
struct StampRow {
    y: i32,
    repeat: u32,
    spans: Vec<(i32, Vec<u8>)>,
}

/// The recorded scanlines of one stroked segment, in buffer coordinates.
#[derive(Clone, Debug)]
pub struct CoverStamp {
    color: Rgba8,
    rows: Vec<StampRow>,
    /// (min_x, min_y, max_x, max_y) covered, inclusive; empty if min > max
    pub bounds: (i32, i32, i32, i32),
}

impl CoverStamp {
    pub fn empty() -> CoverStamp {
        CoverStamp { color: Rgba8::default(), rows: Vec::new(), bounds: (1, 1, 0, 0) }
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The (x offset, cover) pattern of buffer row *y*, if the stamp
    /// covers it with a pattern constant over rows `y0..y1` (the caller
    /// picks a range away from the segment ends).  None when the pattern
    /// varies over the range or the row is not covered.
    fn constant_pattern(&self, y0: i32, y1: i32) -> Option<Vec<(i32, u8)>> {
        let mut pattern: Option<Vec<(i32, u8)>> = None;
        let mut covered_to = y0;
        for row in &self.rows {
            let (ry0, ry1) = (row.y, row.y + row.repeat as i32 + 1);
            if ry1 <= y0 || ry0 >= y1 {
                continue;
            }
            if ry0 > covered_to {
                return None;
            }
            covered_to = covered_to.max(ry1);
            let mut p = Vec::new();
            for (x, covers) in &row.spans {
                for (i, &cv) in covers.iter().enumerate() {
                    if cv != 0 {
                        p.push((x + i as i32, cv));
                    }
                }
            }
            match &pattern {
                None => pattern = Some(p),
                Some(q) if *q != p => return None,
                _ => {}
            }
        }
        if covered_to < y1 {
            return None;
        }
        pattern
    }

    /// The (y offset, cover) pattern at buffer column *x*, constant over
    /// columns `x0..x1`; see `constant_pattern`.
    fn constant_pattern_x(&self, x0: i32, x1: i32) -> Option<Vec<(i32, u8)>> {
        // The cover at column x of each row must not vary over x0..x1.
        let mut pattern = Vec::new();
        for row in &self.rows {
            let mut cover: Option<u8> = None;
            for (sx, covers) in &row.spans {
                let (a, b) = (*sx, *sx + covers.len() as i32);
                if b <= x0 || a >= x1 {
                    continue;
                }
                for cx in a.max(x0)..b.min(x1) {
                    let cv = covers[(cx - sx) as usize];
                    match cover {
                        None => cover = Some(cv),
                        Some(c) if c != cv => return None,
                        _ => {}
                    }
                }
            }
            // columns of x0..x1 outside every span have cover 0
            let covered: i32 = row
                .spans
                .iter()
                .map(|(sx, covers)| {
                    let (a, b) = (*sx, *sx + covers.len() as i32);
                    (b.min(x1) - a.max(x0)).max(0)
                })
                .sum();
            if covered < x1 - x0 {
                match cover {
                    None => cover = Some(0),
                    Some(c) if c != 0 => return None,
                    _ => {}
                }
            }
            if let Some(cv) = cover {
                if cv != 0 {
                    for rep in 0..=row.repeat as i32 {
                        pattern.push((row.y + rep, cv));
                    }
                }
            }
        }
        Some(pattern)
    }
}

/// Simulate a sequence of (colour, alpha) blends over one pixel, exactly
/// as `blend_pix_plain` applied in order.
fn simulate_blends(mut px: [u8; 4], seq: &[(Rgba8, u8)]) -> [u8; 4] {
    let mut rc = Recip::new();
    for &(c, alpha) in seq {
        if alpha == 255 && c.a == 255 {
            px = [c.r, c.g, c.b, 255];
        } else if alpha != 0 {
            blend_pix_plain(&mut px, c.r, c.g, c.b, alpha, &mut rc);
        }
    }
    px
}

/// The result of a blend sequence when it contains a fully opaque blend
/// (alpha 255 of an opaque colour): independent of the initial pixel.
fn saturated_result(seq: &[(Rgba8, u8)]) -> Option<[u8; 4]> {
    let last = seq.iter().rposition(|&(c, a)| a == 255 && c.a == 255)?;
    let c = seq[last].0;
    Some(simulate_blends([c.r, c.g, c.b, 255], &seq[last + 1..]))
}

impl RendererAgg {
    /// Record what `draw_path(gc, path, trans, None)` would stroke, as a
    /// stamp.  The caller expands `gc.cliprect` on the axis along which
    /// the stamp will be replayed (see the module note above).  None for
    /// clip paths, hatches and sketches.
    pub fn record_cover_stamp(
        &self,
        gc: &Gc,
        verts: &[[f64; 2]],
        codes: Option<&[u8]>,
        should_simplify: bool,
        simplify_threshold: f64,
        trans: &TransAffine,
    ) -> Option<CoverStamp> {
        if !Self::can_batch(gc) {
            return None;
        }
        let (w, h, dpi) = (self.width, self.height, self.dpi);
        let mut worker = PathWorker::new();
        worker.ras.reset_clipping();
        Self::set_clipbox_ras(&mut worker.ras, gc.cliprect_d(), w, h);
        let mut curve = path_pipeline(
            SlicePath::new(verts, codes),
            verts.len(),
            codes.is_some(),
            should_simplify,
            simplify_threshold,
            Self::path_trans(trans, h),
            true,
            gc,
            dpi,
            w,
            h,
        );
        let mut recorded = RecordedPath::default();
        worker.record(&mut curve, Face::None, gc, dpi, &mut recorded);
        let color = recorded.stroke?;
        let rec = &recorded.stroke_rows;
        let mut rows = Vec::with_capacity(rec.rows.len());
        let mut bounds = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for &(y, first, n, repeat) in &rec.rows {
            let mut spans = Vec::new();
            for span in &rec.spans[first as usize..(first + n) as usize] {
                let len = span.len.abs();
                let covers: Vec<u8> = if !gc.isaa {
                    vec![255; len as usize]
                } else if span.len < 0 {
                    vec![rec.covers[span.cover_idx as usize]; len as usize]
                } else {
                    rec.covers[span.cover_idx as usize..span.cover_idx as usize + len as usize].to_vec()
                };
                bounds.0 = bounds.0.min(span.x);
                bounds.2 = bounds.2.max(span.x + len - 1);
                spans.push((span.x, covers));
            }
            bounds.1 = bounds.1.min(y);
            bounds.3 = bounds.3.max(y + repeat as i32);
            rows.push(StampRow { y, repeat, spans });
        }
        if rows.is_empty() {
            bounds = (1, 1, 0, 0);
        }
        Some(CoverStamp { color, rows, bounds })
    }

    /// Replay *stamp* at integer offset (dx, dy), clipped to the buffer
    /// rectangle `clip` (x0, y0, x1, y1; exclusive) and, if given, to
    /// buffer rows `rows.0..rows.1`.
    pub fn apply_cover_stamp(
        &mut self,
        stamp: &CoverStamp,
        dx: i32,
        dy: i32,
        clip: (i32, i32, i32, i32),
        rows: Option<(i32, i32)>,
        cols: Option<(i32, i32)>,
    ) {
        self.flush_clear();
        self.uniform = None;
        if stamp.color.is_transparent() {
            return;
        }
        let (mut cx0, cy0, mut cx1, cy1) = clip;
        if let Some((a, b)) = cols {
            cx0 = cx0.max(a);
            cx1 = cx1.min(b);
        }
        let (ry0, ry1) = rows.unwrap_or((i32::MIN, i32::MAX));
        for row in &stamp.rows {
            let y_start = (row.y + dy).max(cy0).max(ry0);
            let y_end = (row.y + dy + row.repeat as i32 + 1).min(cy1).min(ry1);
            for y in y_start..y_end {
                for (sx, covers) in &row.spans {
                    let x0 = (sx + dx).max(cx0);
                    let x1 = (sx + dx + covers.len() as i32).min(cx1);
                    if x1 > x0 {
                        let off = (x0 - sx - dx) as usize;
                        self.pixf.blend_solid_hspan(
                            x0,
                            y,
                            (x1 - x0) as u32,
                            &stamp.color,
                            &covers[off..off + (x1 - x0) as usize],
                        );
                    }
                }
            }
        }
    }

    /// Draw many vertical stamps (each with its x offset, in draw order)
    /// over buffer rows `rows.0..rows.1`, where every stamp's cover
    /// pattern is constant, by applying each column's blend sequence
    /// once per distinct initial pixel.  Clipped to `clip`.  Returns
    /// false (drawing nothing) when a pattern is not constant.
    pub fn batch_vertical_stamps(
        &mut self,
        stamps: &[(&CoverStamp, i32)],
        clip: (i32, i32, i32, i32),
        rows: (i32, i32),
    ) -> bool {
        self.flush_clear();
        self.uniform = None;
        let (cx0, cy0, cx1, cy1) = clip;
        let (ry0, ry1) = (rows.0.max(cy0), rows.1.min(cy1));
        if ry1 <= ry0 || cx1 <= cx0 {
            return true;
        }
        // Per-column blend sequences, in draw order.
        let width = (cx1 - cx0) as usize;
        let mut seqs: Vec<Vec<(Rgba8, u8)>> = vec![Vec::new(); width];
        // Cache the constant pattern per distinct stamp.
        let mut patterns: Vec<(*const CoverStamp, Vec<(i32, u8)>)> = Vec::new();
        for &(stamp, dx) in stamps {
            if stamp.color.is_transparent() {
                continue;
            }
            let key = stamp as *const CoverStamp;
            let pattern = match patterns.iter().find(|(k, _)| *k == key) {
                Some((_, p)) => p.clone(),
                None => match stamp.constant_pattern(rows.0, rows.1) {
                    Some(p) => {
                        patterns.push((key, p.clone()));
                        p
                    }
                    None => return false,
                },
            };
            for (off, cover) in pattern {
                let col = off + dx;
                if col >= cx0 && col < cx1 {
                    let alpha = mult_cover(stamp.color.a, cover);
                    if alpha != 0 {
                        seqs[(col - cx0) as usize].push((stamp.color, alpha));
                    }
                }
            }
        }
        self.apply_column_sequences(&seqs, cx0, ry0, ry1);
        true
    }

    /// Apply per-column blend sequences to rows `ry0..ry1`; column i of
    /// *seqs* is buffer column `cx0 + i`.
    fn apply_column_sequences(&mut self, seqs: &[Vec<(Rgba8, u8)>], cx0: i32, ry0: i32, ry1: i32) {
        let stride = self.width as usize * 4;
        // Per column: a saturated result, or a cache of initial -> final.
        enum Col {
            Empty,
            Saturated([u8; 4]),
            Cached(Vec<([u8; 4], [u8; 4])>),
        }
        let mut cols: Vec<Col> = seqs
            .iter()
            .map(|seq| {
                if seq.is_empty() {
                    Col::Empty
                } else if let Some(px) = saturated_result(seq) {
                    Col::Saturated(px)
                } else {
                    Col::Cached(Vec::new())
                }
            })
            .collect();
        for y in ry0..ry1 {
            let row_off = y as usize * stride;
            for (i, col) in cols.iter_mut().enumerate() {
                let o = row_off + (cx0 as usize + i) * 4;
                match col {
                    Col::Empty => {}
                    Col::Saturated(px) => {
                        self.pixf.buf[o..o + 4].copy_from_slice(px);
                    }
                    Col::Cached(cache) => {
                        let px: [u8; 4] = self.pixf.buf[o..o + 4].try_into().unwrap();
                        let out = match cache.iter().find(|(init, _)| *init == px) {
                            Some((_, out)) => *out,
                            None => {
                                let out = simulate_blends(px, &seqs[i]);
                                cache.push((px, out));
                                out
                            }
                        };
                        self.pixf.buf[o..o + 4].copy_from_slice(&out);
                    }
                }
            }
        }
    }

    /// Draw many horizontal stamps (each with its y offset, in draw
    /// order) over buffer columns `cols.0..cols.1`, where every stamp's
    /// cover pattern is constant; the transpose of
    /// `batch_vertical_stamps`.
    pub fn batch_horizontal_stamps(
        &mut self,
        stamps: &[(&CoverStamp, i32)],
        clip: (i32, i32, i32, i32),
        cols: (i32, i32),
    ) -> bool {
        self.flush_clear();
        self.uniform = None;
        let (cx0, cy0, cx1, cy1) = clip;
        let (rx0, rx1) = (cols.0.max(cx0), cols.1.min(cx1));
        if rx1 <= rx0 || cy1 <= cy0 {
            return true;
        }
        let height = (cy1 - cy0) as usize;
        let mut seqs: Vec<Vec<(Rgba8, u8)>> = vec![Vec::new(); height];
        let mut patterns: Vec<(*const CoverStamp, Vec<(i32, u8)>)> = Vec::new();
        for &(stamp, dy) in stamps {
            if stamp.color.is_transparent() {
                continue;
            }
            let key = stamp as *const CoverStamp;
            let pattern = match patterns.iter().find(|(k, _)| *k == key) {
                Some((_, p)) => p.clone(),
                None => match stamp.constant_pattern_x(cols.0, cols.1) {
                    Some(p) => {
                        patterns.push((key, p.clone()));
                        p
                    }
                    None => return false,
                },
            };
            for (off, cover) in pattern {
                let row = off + dy;
                if row >= cy0 && row < cy1 {
                    let alpha = mult_cover(stamp.color.a, cover);
                    if alpha != 0 {
                        seqs[(row - cy0) as usize].push((stamp.color, alpha));
                    }
                }
            }
        }
        // Per row: apply its sequence across the interior columns.
        let stride = self.width as usize * 4;
        for (i, seq) in seqs.iter().enumerate() {
            if seq.is_empty() {
                continue;
            }
            let y = cy0 + i as i32;
            let row_off = y as usize * stride;
            if let Some(px) = saturated_result(seq) {
                for x in rx0..rx1 {
                    let o = row_off + x as usize * 4;
                    self.pixf.buf[o..o + 4].copy_from_slice(&px);
                }
            } else {
                let mut cache: Vec<([u8; 4], [u8; 4])> = Vec::new();
                for x in rx0..rx1 {
                    let o = row_off + x as usize * 4;
                    let px: [u8; 4] = self.pixf.buf[o..o + 4].try_into().unwrap();
                    let out = match cache.iter().find(|(init, _)| *init == px) {
                        Some((_, out)) => *out,
                        None => {
                            let out = simulate_blends(px, seq);
                            cache.push((px, out));
                            out
                        }
                    };
                    self.pixf.buf[o..o + 4].copy_from_slice(&out);
                }
            }
        }
        true
    }

    /// Render a marker stamp at buffer position (dx, dy) with the clip
    /// rectangle of its graphics context, as `draw_markers` does for one
    /// point (no clip path).
    pub fn stamp_marker(&mut self, stamp: &MarkerStamp, dx: i32, dy: i32, cliprect: Option<[f64; 4]>) {
        self.flush_clear();
        self.uniform = None;
        if !stamp.clipping_rect.hit_test(dx as f64, dy as f64) {
            return;
        }
        let (w, h) = (self.width, self.height);
        let mut rb = RendererBase::new(&mut self.pixf);
        Self::set_clipbox_rb(&mut rb, cliprect.unwrap_or([0.0; 4]), w, h);
        stamp.render(dx, dy, &mut rb);
    }

    /// The buffer rectangle a graphics context's clip rectangle clips
    /// rasterized scanlines to (x0, y0, x1, y1; exclusive), as
    /// `set_clipbox_ras` computes it.
    pub fn clip_buffer_rect(&self, cliprect: Option<[f64; 4]>) -> (i32, i32, i32, i32) {
        match cliprect {
            Some([x1, y1, x2, y2]) if x1 != 0.0 || y1 != 0.0 || x2 != 0.0 || y2 != 0.0 => {
                let h = self.height as f64;
                let xa = ((x1 + 0.5).floor() as i32).max(0);
                let xb = ((x2 + 0.5).floor() as i32).min(self.width as i32);
                let ya = ((h - y2 + 0.5).floor() as i32).max(0);
                let yb = ((h - y1 + 0.5).floor() as i32).min(self.height as i32);
                (xa.min(xb), ya.min(yb), xa.max(xb), ya.max(yb))
            }
            _ => (0, 0, self.width as i32, self.height as i32),
        }
    }
}

impl CoverStamp {
    /// The longest contiguous range of buffer rows (vertical stamp) or
    /// columns (horizontal stamp) over which the cover pattern is
    /// constant, if it is at least 8 long: the stamp's interior, away
    /// from the segment ends.  Returns the range and the pattern
    /// (offset, cover) there.
    pub fn interior_range(&self, vertical: bool) -> Option<((i32, i32), Vec<(i32, u8)>)> {
        if vertical {
            // Row groups in order, each with its pattern.
            let mut best: Option<((i32, i32), Vec<(i32, u8)>)> = None;
            for row in &self.rows {
                let (y0, y1) = (row.y, row.y + row.repeat as i32 + 1);
                let mut p = Vec::new();
                for (x, covers) in &row.spans {
                    for (i, &cv) in covers.iter().enumerate() {
                        if cv != 0 {
                            p.push((x + i as i32, cv));
                        }
                    }
                }
                match &mut best {
                    Some((range, pat)) if *pat == p && range.1 == y0 => range.1 = y1,
                    _ => {
                        if best.as_ref().map(|(r, _)| r.1 - r.0).unwrap_or(0) < y1 - y0 {
                            best = Some(((y0, y1), p));
                        }
                    }
                }
            }
            // The merge above only extends the current best; a later
            // equal-pattern group separated by a different one is a
            // separate candidate, which is fine (we take the longest).
            best.filter(|(r, _)| r.1 - r.0 >= 8)
        } else {
            let (x0, x1) = (self.bounds.0, self.bounds.2 + 1);
            if x1 - x0 < 8 {
                return None;
            }
            let pattern_at = |x: i32| -> Vec<(i32, u8)> {
                let mut p = Vec::new();
                for row in &self.rows {
                    for (sx, covers) in &row.spans {
                        if x >= *sx && x < sx + covers.len() as i32 {
                            let cv = covers[(x - sx) as usize];
                            if cv != 0 {
                                for rep in 0..=row.repeat as i32 {
                                    p.push((row.y + rep, cv));
                                }
                            }
                        }
                    }
                }
                p
            };
            let mut best: Option<((i32, i32), Vec<(i32, u8)>)> = None;
            let mut start = x0;
            let mut pat = pattern_at(x0);
            for x in x0 + 1..=x1 {
                let p = if x < x1 { pattern_at(x) } else { Vec::new() };
                if p != pat {
                    if best.as_ref().map(|(r, _)| r.1 - r.0).unwrap_or(0) < x - start {
                        best = Some(((start, x), pat.clone()));
                    }
                    start = x;
                    pat = p;
                }
            }
            best.filter(|(r, _)| r.1 - r.0 >= 8)
        }
    }
}

impl RendererAgg {
    /// The Agg-buffer coordinates `draw_path`'s pipeline gives a point
    /// given in the path's (non-affine-transformed) coordinates with
    /// affine transform *trans*: the same arithmetic as the pipeline.
    pub fn agg_point(&self, trans: &TransAffine, point: [f64; 2]) -> (f64, f64) {
        let t = Self::path_trans(trans, self.height);
        let (mut x, mut y) = (point[0], point[1]);
        t.transform(&mut x, &mut y);
        (x, y)
    }

    /// The buffer position `draw_markers` stamps a marker at, for a point
    /// given as in `agg_point`.
    pub fn marker_position(&self, trans: &TransAffine, point: [f64; 2]) -> (i32, i32) {
        let t = Self::marker_points_trans(trans, self.height);
        let (mut x, mut y) = (point[0], point[1]);
        t.transform(&mut x, &mut y);
        (x.floor() as i32, y.floor() as i32)
    }
}

impl RendererAgg {
    /// Blend a glyph bitmap's non-zero cover runs at buffer position
    /// (left, top_row); the caller has checked it lies inside the canvas
    /// and the graphics context has no clip rectangle (the fast path of
    /// `draw_text_image`).
    pub fn blend_glyph_spans(
        &mut self,
        gc: &Gc,
        buffer: &[u8],
        img_w: usize,
        spans: &[(i32, i32, i32)],
        left: i32,
        top_row: i32,
    ) {
        self.flush_clear();
        self.uniform = None;
        let c = gc.color.to_rgba8();
        if c.is_transparent() {
            return;
        }
        for &(row, x0, x1) in spans {
            let start = row as usize * img_w + x0 as usize;
            self.pixf.blend_solid_hspan(
                left + x0,
                top_row + row,
                (x1 - x0) as u32,
                &c,
                &buffer[start..start + (x1 - x0) as usize],
            );
        }
    }

    /// Apply per-pixel blend sequences of one colour over the rectangle
    /// `rect` (x0, y0, x1, y1; exclusive, inside the image): pixel
    /// (x, y) of the rectangle receives `alphas[offsets[i]..offsets[i+1]]`
    /// (i in row-major order) as `blend_pix_plain` alphas of *color*, in
    /// order -- exactly the sequential blends, simulated per pixel.
    /// This is the mass tick-label band: tens of thousands of labels
    /// overlap in a band of a few thousand pixels, so each pixel's
    /// sequence is folded once (stopping when it saturates to the label
    /// colour) instead of blending every glyph span.
    pub fn apply_label_band(&mut self, rect: (i32, i32, i32, i32), offsets: &[u32], alphas: &[u8], color: Rgba8) {
        self.flush_clear();
        self.uniform = None;
        if color.is_transparent() || rect.2 <= rect.0 || rect.3 <= rect.1 {
            return;
        }
        let (w, rw) = (self.width as usize, (rect.2 - rect.0) as usize);
        struct BufPtr(*mut u8);
        unsafe impl Send for BufPtr {}
        unsafe impl Sync for BufPtr {}
        let buf = BufPtr(self.pixf.buf.as_mut_ptr());
        let buf = &buf;
        let rows: Vec<(i32, i32)> = {
            let threads = crate::pool::threads();
            let n = if alphas.len() < 65536 { 1 } else { (threads * 2).min((rect.3 - rect.1) as usize) };
            let chunk = ((rect.3 - rect.1) as usize).div_ceil(n.max(1)) as i32;
            (0..n as i32).map(|c| (rect.1 + c * chunk, (rect.1 + (c + 1) * chunk).min(rect.3))).filter(|r| r.0 < r.1).collect()
        };
        crate::pool::for_each(crate::pool::threads(), rows, |(ry0, ry1)| {
            // Opaque-destination blend constants by alpha.
            let mut consts: [Option<(u32, u32, u32, u32, u64)>; 256] = [None; 256];
            let mut rc = Recip::new();
            for y in ry0..ry1 {
                for x in rect.0..rect.2 {
                    let i = (y - rect.1) as usize * rw + (x - rect.0) as usize;
                    let seq = &alphas[offsets[i] as usize..offsets[i + 1] as usize];
                    if seq.is_empty() {
                        continue;
                    }
                    // SAFETY: row bands are disjoint; the rectangle is
                    // inside the image and the buffer outlives the region.
                    let px = unsafe { std::slice::from_raw_parts_mut(buf.0.add((y as usize * w + x as usize) * 4), 4) };
                    let mut p: [u8; 4] = px.try_into().unwrap();
                    for &alpha in seq {
                        if alpha == 255 && color.a == 255 {
                            p = [color.r, color.g, color.b, 255];
                            break;
                        }
                        if p[3] == 255 {
                            if p == [color.r, color.g, color.b, 255] {
                                break;
                            }
                            let (nr, ng, nb, k, m) = *consts[alpha as usize]
                                .get_or_insert_with(|| opaque_blend_constants(&color, alpha));
                            p[0] = quotient(nr + p[0] as u32 * k, m);
                            p[1] = quotient(ng + p[1] as u32 * k, m);
                            p[2] = quotient(nb + p[2] as u32 * k, m);
                        } else {
                            blend_pix_plain(&mut p, color.r, color.g, color.b, alpha, &mut rc);
                        }
                    }
                    px.copy_from_slice(&p);
                }
            }
        });
    }

    /// [`apply_label_band`] with a colour per blend: `packed` entries
    /// are `r | g<<8 | b<<16 | a<<24 | alpha<<32`.
    pub fn apply_label_band_multi(&mut self, rect: (i32, i32, i32, i32), offsets: &[u32], packed: &[u64]) {
        self.flush_clear();
        self.uniform = None;
        if rect.2 <= rect.0 || rect.3 <= rect.1 {
            return;
        }
        let (w, rw) = (self.width as usize, (rect.2 - rect.0) as usize);
        struct BufPtr(*mut u8);
        unsafe impl Send for BufPtr {}
        unsafe impl Sync for BufPtr {}
        let buf = BufPtr(self.pixf.buf.as_mut_ptr());
        let buf = &buf;
        let rows: Vec<(i32, i32)> = {
            let threads = crate::pool::threads();
            let n = if packed.len() < 65536 { 1 } else { (threads * 2).min((rect.3 - rect.1) as usize) };
            let chunk = ((rect.3 - rect.1) as usize).div_ceil(n.max(1)) as i32;
            (0..n as i32).map(|c| (rect.1 + c * chunk, (rect.1 + (c + 1) * chunk).min(rect.3))).filter(|r| r.0 < r.1).collect()
        };
        crate::pool::for_each(crate::pool::threads(), rows, |(ry0, ry1)| {
            let mut consts: Vec<Vec<(u32, (u32, u32, u32, u32, u64))>> = Vec::new();
            consts.resize_with(256, Vec::new);
            let mut rc = Recip::new();
            for y in ry0..ry1 {
                for x in rect.0..rect.2 {
                    let i = (y - rect.1) as usize * rw + (x - rect.0) as usize;
                    let seq = &packed[offsets[i] as usize..offsets[i + 1] as usize];
                    if seq.is_empty() {
                        continue;
                    }
                    // SAFETY: as in apply_label_band.
                    let px = unsafe { std::slice::from_raw_parts_mut(buf.0.add((y as usize * w + x as usize) * 4), 4) };
                    let mut p: [u8; 4] = px.try_into().unwrap();
                    for &entry in seq {
                        let color = Rgba8::new(entry as u8, (entry >> 8) as u8, (entry >> 16) as u8, (entry >> 24) as u8);
                        let alpha = (entry >> 32) as u8;
                        if alpha == 255 && color.a == 255 {
                            p = [color.r, color.g, color.b, 255];
                        } else if p[3] == 255 {
                            let key = entry as u32 & 0x00ff_ffff;
                            let slot = &mut consts[alpha as usize];
                            let (nr, ng, nb, k, m) = match slot.iter().find(|(c, _)| *c == key) {
                                Some((_, v)) => *v,
                                None => {
                                    let v = opaque_blend_constants(&color, alpha);
                                    slot.push((key, v));
                                    v
                                }
                            };
                            p[0] = quotient(nr + p[0] as u32 * k, m);
                            p[1] = quotient(ng + p[1] as u32 * k, m);
                            p[2] = quotient(nb + p[2] as u32 * k, m);
                        } else {
                            blend_pix_plain(&mut p, color.r, color.g, color.b, alpha, &mut rc);
                        }
                    }
                    px.copy_from_slice(&p);
                }
            }
        });
    }
}


// ---------------------------------------------------------------------------
// Column spans: many small artists accumulated per pixel column.
//
// A `ColumnSpan` is one blend of a solid colour with a constant alpha over
// a vertical run of pixels in one column: exactly what one pixel column of
// a recorded scanline row (repeated over the rows it covers) blends.  When
// very many artists overlap in few columns (mass boxplots: tens of boxes
// per pixel column), drawing them artist by artist re-blends the same
// pixels hundreds of times.  Instead the spans of all the artists are
// collected per column in draw order and each column is swept once: between
// two span ends the sequence of blends a pixel receives is constant, so it
// is simulated once per distinct initial pixel in the interval (with the
// saturated shortcut of `saturated_result`), exactly as the sequential
// blends would compute it.  No alpha-compositing approximation is involved.

/// One blend over the pixels (col, y0..y1): `blend_pix_plain` of *color*
/// with *alpha*, or a copy of *color* when *alpha* is 255 (which only
/// happens for an opaque colour at full cover, where the sequential
/// renderer also copies).
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnSpan {
    pub col: i32,
    pub y0: i32,
    pub y1: i32,
    pub color: Rgba8,
    pub alpha: u8,
}

/// The column spans of recorded scanlines of one colour, appended to *out*
/// in row order (spans of one column keep their relative order).
fn spans_from_recorded(color: Rgba8, rec: &Recorded, out: &mut Vec<ColumnSpan>) {
    if color.is_transparent() {
        return;
    }
    for &(y, first, n, repeat) in &rec.rows {
        for span in &rec.spans[first as usize..(first + n) as usize] {
            let len = span.len.abs();
            for k in 0..len {
                let cover = if span.len < 0 {
                    rec.covers[span.cover_idx as usize]
                } else {
                    rec.covers[span.cover_idx as usize + k as usize]
                };
                let alpha = mult_cover(color.a, cover);
                if alpha != 0 {
                    out.push(ColumnSpan { col: span.x + k, y0: y, y1: y + repeat as i32 + 1, color, alpha });
                }
            }
        }
    }
}

/// The column spans of a recorded path (face, then stroke).
fn spans_from_recorded_path(rec: &RecordedPath, out: &mut Vec<ColumnSpan>) {
    if let Some(fc) = rec.face {
        spans_from_recorded(fc, &rec.face_rows, out);
    }
    if let Some(ec) = rec.stroke {
        spans_from_recorded(ec, &rec.stroke_rows, out);
    }
}

/// Merge vertically contiguous spans of a column with the same colour and
/// alpha (stable sort by column first, so the order within a column, which
/// is the draw order, is preserved; two spans are only merged when no other
/// span of the column sits between them in that order).
fn merge_column_spans(spans: &mut Vec<ColumnSpan>) {
    spans.sort_by_key(|s| s.col);
    let mut w = 0usize;
    for r in 0..spans.len() {
        let s = spans[r];
        if w > 0 {
            let p = &mut spans[w - 1];
            if p.col == s.col && p.color == s.color && p.alpha == s.alpha && p.y1 == s.y0 {
                p.y1 = s.y1;
                continue;
            }
        }
        spans[w] = s;
        w += 1;
    }
    spans.truncate(w);
}

/// The column spans of stored scanlines of one colour (a marker stamp).
fn spans_from_storage(color: Rgba8, storage: &ScanlineStorage, out: &mut Vec<ColumnSpan>) {
    if color.is_transparent() {
        return;
    }
    for sl in &storage.scanlines {
        for span in &storage.spans[sl.span_start as usize..(sl.span_start + sl.num_spans) as usize] {
            let len = span.len.abs();
            for k in 0..len {
                let cover = if span.len < 0 {
                    storage.covers[span.cover_idx as usize]
                } else {
                    storage.covers[span.cover_idx as usize + k as usize]
                };
                let alpha = mult_cover(color.a, cover);
                if alpha != 0 {
                    out.push(ColumnSpan { col: span.x + k, y0: sl.y, y1: sl.y + 1, color, alpha });
                }
            }
        }
    }
}

impl RendererAgg {
    /// The combined transform `draw_path` applies to path vertices
    /// (see `agg_point`), for transforming many points.
    pub fn agg_trans(&self, trans: &TransAffine) -> TransAffine {
        Self::path_trans(trans, self.height)
    }

    /// The combined transform `draw_markers` applies to marker points.
    pub fn marker_trans(&self, trans: &TransAffine) -> TransAffine {
        Self::marker_points_trans(trans, self.height)
    }

    /// Record the path of *op* exactly as `draw_artists` records it and
    /// return its column spans in buffer coordinates.  The image is not
    /// modified.
    pub fn record_path_op_spans(&self, op: &ArtistOp<'_>) -> Vec<ColumnSpan> {
        let mut worker = PathWorker::new();
        let mut recorded = RecordedArtist::default();
        // (only the path is wanted; markers are handled by the caller)
        let path_only = ArtistOp { path: op.path.as_ref().map(|p| PathOp { ..*p }), markers: None };
        recorded.record(&mut worker, &path_only, self.width, self.height, self.dpi);
        let mut out = Vec::new();
        spans_from_recorded_path(&recorded.path, &mut out);
        merge_column_spans(&mut out);
        out
    }

    /// Record a path whose vertices are already in Agg buffer coordinates
    /// after the snapper (the caller snapped them and checked the clipper
    /// and simplifier would not change them), at a canonical offset, and
    /// return its column spans relative to the given vertices.  Recording
    /// once per distinct relative geometry and replaying the spans at
    /// whole-pixel offsets gives the same pixels as recording each artist
    /// where it stands: the rasterizer works in 1/256-pixel fixed point.
    pub fn record_snapped_spans(
        &self,
        gc: &Gc,
        face: Option<Rgba>,
        snapped: &[[f64; 2]],
        codes: Option<&[u8]>,
    ) -> Vec<ColumnSpan> {
        const OFFSET: f64 = 4096.0;
        let verts: Vec<[f64; 2]> = snapped.iter().map(|p| [p[0] + OFFSET, p[1] + OFFSET]).collect();
        let mut worker = PathWorker::new();
        worker.ras.reset_clipping();
        worker.ras.clip_box(-1.0e6, -1.0e6, 1.0e6, 1.0e6);
        let face = match face {
            Some(f) if f.a != 0.0 => Face::Some(f.to_rgba8()),
            _ => Face::None,
        };
        let mut curve = ConvCurve::new(SlicePath::new(&verts, codes));
        let mut recorded = RecordedPath::default();
        worker.record(&mut curve, face, gc, self.dpi, &mut recorded);
        let mut out = Vec::new();
        spans_from_recorded_path(&recorded, &mut out);
        for s in &mut out {
            s.col -= OFFSET as i32;
            s.y0 -= OFFSET as i32;
            s.y1 -= OFFSET as i32;
        }
        merge_column_spans(&mut out);
        out
    }

    /// The column spans of a marker stamp relative to the position it is
    /// stamped at (fill, then stroke, as `MarkerStamp::render` blends).
    pub fn marker_template_spans(&self, stamp: &MarkerStamp) -> Vec<ColumnSpan> {
        let mut out = Vec::new();
        if let Some((fb, fc)) = &stamp.fill {
            spans_from_storage(*fc, fb, &mut out);
        }
        spans_from_storage(stamp.edge, &stamp.stroke, &mut out);
        merge_column_spans(&mut out);
        out
    }

    /// Whether `draw_markers` stamps a marker at buffer position (dx, dy)
    /// at all (its culling test).
    pub fn marker_hit(&self, stamp: &MarkerStamp, dx: i32, dy: i32) -> bool {
        stamp.clipping_rect.hit_test(dx as f64, dy as f64)
    }

    /// The buffer rectangle (x0, y0, x1, y1; exclusive) marker stamps with
    /// the clip rectangle *cliprect* are clipped to, as `set_clipbox_rb`
    /// and `RendererBase::clip_box` compute it.
    pub fn marker_clip_rect(&self, cliprect: Option<[f64; 4]>) -> (i32, i32, i32, i32) {
        let (w, h) = (self.width as i32, self.height as i32);
        match cliprect {
            Some([x1, y1, x2, y2]) if x1 != 0.0 || y1 != 0.0 || x2 != 0.0 || y2 != 0.0 => {
                let hf = self.height as f64;
                let xa = ((x1 + 0.5).floor() as i32).max(0);
                let xb = ((x2 + 0.5).floor() as i32).min(w);
                let ya = ((hf - y1 + 0.5).floor() as i32).max(0);
                let yb = ((hf - y2 + 0.5).floor() as i32).min(h);
                // RendererBase::clip_box normalizes and intersects the
                // inclusive rectangle with the image.
                let (xlo, xhi) = (xa.min(xb).max(0), xa.max(xb).min(w - 1));
                let (ylo, yhi) = (ya.min(yb).max(0), ya.max(yb).min(h - 1));
                if xhi < xlo || yhi < ylo {
                    (0, 0, 0, 0)
                } else {
                    (xlo, ylo, xhi + 1, yhi + 1)
                }
            }
            _ => (0, 0, w, h),
        }
    }

    /// Apply *spans* (in draw order, clipped to the image) to the image:
    /// every pixel receives its spans' blends in order, simulated per
    /// interval of constant sequence (see the module note above).
    pub fn apply_column_spans(&mut self, spans: &[ColumnSpan], threads: usize) {
        self.flush_clear();
        self.uniform = None;
        if spans.is_empty() {
            return;
        }
        let (w, h) = (self.width as usize, self.height as i32);
        // Counting-sort the spans by column (stable, so each column keeps
        // draw order) into one arena; emission appends to a single vector
        // instead of pushing into thousands of per-column vectors.  The
        // sort is parallel over chunks of spans: each chunk's spans of a
        // column land in their own segment of the arena, in chunk order.
        let nchunks = if spans.len() < 65536 { 1 } else { threads.max(1) };
        let chunk_len = spans.len().div_ceil(nchunks);
        let mut counts = vec![0u32; nchunks * (w + 1)];
        {
            let counts_ptr = counts.as_mut_ptr() as usize;
            crate::pool::run(nchunks, |c| {
                // clamped: rounding chunk_len up can leave trailing
                // chunks starting past the end (see batch.rs)
                let lo = (c * chunk_len).min(spans.len());
                let hi = ((c + 1) * chunk_len).min(spans.len());
                // SAFETY: chunk c writes only its own row of counts.
                let row = unsafe { std::slice::from_raw_parts_mut((counts_ptr as *mut u32).add(c * (w + 1)), w + 1) };
                for s in &spans[lo..hi] {
                    row[s.col as usize + 1] += 1;
                }
            });
        }
        // offsets[col]: arena start of the column; cursor[c][col]: where
        // chunk c's spans of the column go.
        let mut offsets = vec![0u32; w + 1];
        let mut cursor = vec![0u32; nchunks * w];
        let mut running = 0u32;
        for col in 0..w {
            offsets[col] = running;
            for c in 0..nchunks {
                cursor[c * w + col] = running;
                running += counts[c * (w + 1) + col + 1];
            }
        }
        offsets[w] = running;
        // Every arena slot is overwritten by the scatter below (the
        // counts sum to spans.len()); it is still zero-initialized
        // first, as `Vec::set_len` on uninitialized elements is UB
        // however plain the element type.  The memset is over memory
        // the scatter is about to write anyway.
        let mut arena: Vec<ColumnSpan> = vec![ColumnSpan::default(); spans.len()];
        {
            let arena_ptr = arena.as_mut_ptr() as usize;
            let cursor_ptr = cursor.as_mut_ptr() as usize;
            crate::pool::run(nchunks, |c| {
                // clamped: rounding chunk_len up can leave trailing
                // chunks starting past the end (see batch.rs)
                let lo = (c * chunk_len).min(spans.len());
                let hi = ((c + 1) * chunk_len).min(spans.len());
                // SAFETY: chunk c writes only its own arena segments
                // (see cursor construction) and its own cursor row.
                let cur = unsafe { std::slice::from_raw_parts_mut((cursor_ptr as *mut u32).add(c * w), w) };
                for s in &spans[lo..hi] {
                    let k = &mut cur[s.col as usize];
                    unsafe { *(arena_ptr as *mut ColumnSpan).add(*k as usize) = *s };
                    *k += 1;
                }
            });
        }
        let columns: Vec<&[ColumnSpan]> = (0..w)
            .map(|c| &arena[offsets[c] as usize..offsets[c + 1] as usize])
            .collect();
        // Sweep in tiles of columns through a scratch tile: writing one
        // column of the image directly strides across the whole buffer
        // and thrashes the cache, while a tile is copied in and out row
        // by row.  Tiles are disjoint sets of pixels, so threads sweeping
        // different tiles write disjoint bytes of the buffer.
        const TILE: usize = 64;
        struct BufPtr(*mut u8);
        unsafe impl Send for BufPtr {}
        unsafe impl Sync for BufPtr {}
        let buf = BufPtr(self.pixf.buf.as_mut_ptr());
        let buf = &buf;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = |_: usize| {
            let mut scratch = ColumnScratch::default();
            let mut tile: Vec<u8> = Vec::new();
            loop {
                let c0 = next.fetch_add(TILE, std::sync::atomic::Ordering::Relaxed);
                if c0 >= columns.len() {
                    break;
                }
                let c1 = (c0 + TILE).min(columns.len());
                // The rows this tile's spans touch.
                let (mut ty0, mut ty1) = (h, 0i32);
                for spans in &columns[c0..c1] {
                    for s in *spans {
                        ty0 = ty0.min(s.y0);
                        ty1 = ty1.max(s.y1);
                    }
                }
                if ty1 <= ty0 {
                    continue;
                }
                let tw = c1 - c0;
                let th = (ty1 - ty0) as usize;
                tile.resize(tw * th * 4, 0);
                // SAFETY: tiles are disjoint (see above), the buffer
                // outlives the pool region, and the tile is this
                // thread's own.  The tile's row 0 is image row ty0;
                // sweep_column is given spans shifted by -ty0 through
                // its row offset parameter.
                unsafe {
                    for y in 0..th {
                        let src = std::slice::from_raw_parts(buf.0.add(((ty0 as usize + y) * w + c0) * 4), tw * 4);
                        tile[y * tw * 4..(y + 1) * tw * 4].copy_from_slice(src);
                    }
                    for col in c0..c1 {
                        let spans = columns[col];
                        if !spans.is_empty() {
                            sweep_column(tile.as_mut_ptr(), tw, ty0, ty1, (col - c0) as i32, spans, &mut scratch);
                        }
                    }
                    for y in 0..th {
                        let dst = std::slice::from_raw_parts_mut(buf.0.add(((ty0 as usize + y) * w + c0) * 4), tw * 4);
                        dst.copy_from_slice(&tile[y * tw * 4..(y + 1) * tw * 4]);
                    }
                }
            }
        };
        let threads = if spans.len() < 8192 { 1 } else { threads.max(1) };
        crate::pool::run(threads, work);
    }
}

/// Scratch buffers of `sweep_column`, reused between columns.
#[derive(Default)]
struct ColumnScratch {
    /// (y, span index, is_start) sorted by y
    events: Vec<(i32, u32, bool)>,
    sorted: Vec<(i32, u32, bool)>,
    counts: Vec<u32>,
    /// span indices currently covering the sweep row, in draw order
    active: Vec<u32>,
    cache: Vec<([u8; 4], [u8; 4])>,
    /// opaque-destination blend constants by alpha, then colour
    consts: Vec<Vec<(u32, (u32, u32, u32, u32, u64))>>,
}


/// Blend one column's spans over the tile column, in draw order: the
/// sequential blends, but with the per-artist rasterization already done
/// (the spans are the recorded scanlines) and opaque-destination blend
/// constants cached per colour and alpha.  For ordinary overlap this
/// beats simulating each interval's sequence (whose overhead per interval
/// exceeds the blends it saves); for extreme overlap -- tall spans many
/// deep -- the interval simulation wins and is used instead.
unsafe fn sweep_column(
    buf: *mut u8,
    width: usize,
    row0: i32,
    row1: i32,
    col: i32,
    spans: &[ColumnSpan],
    sc: &mut ColumnScratch,
) {
    let touch: i64 = spans.iter().map(|s| (s.y1 - s.y0) as i64).sum();
    if touch > spans.len() as i64 * 40 {
        // SAFETY: same contract as this function.
        unsafe { sweep_column_intervals(buf, width, row0, row1, col, spans, sc) }
        return;
    }
    if sc.consts.is_empty() {
        sc.consts.resize_with(256, Vec::new);
    }
    let stride = width * 4;
    for s in spans {
        let y0 = s.y0.max(row0);
        let y1 = s.y1.min(row1);
        if y1 <= y0 {
            continue;
        }
        // SAFETY: (col, y0..y1) is inside the tile; see apply_column_spans.
        let mut ptr = unsafe { buf.add(((y0 - row0) as usize * width + col as usize) * 4) };
        if s.alpha == 255 && s.color.a == 255 {
            let pat = [s.color.r, s.color.g, s.color.b, 255];
            for _ in y0..y1 {
                unsafe { std::ptr::copy_nonoverlapping(pat.as_ptr(), ptr, 4) };
                ptr = unsafe { ptr.add(stride) };
            }
            continue;
        }
        let key = u32::from_le_bytes([s.color.r, s.color.g, s.color.b, 0]);
        let slot = &mut sc.consts[s.alpha as usize];
        let (nr, ng, nb, k, m) = match slot.iter().find(|(c, _)| *c == key) {
            Some((_, v)) => *v,
            None => {
                let v = opaque_blend_constants(&s.color, s.alpha);
                slot.push((key, v));
                v
            }
        };
        let mut rc = Recip::new();
        for _ in y0..y1 {
            // SAFETY: see above.
            let px = unsafe { std::slice::from_raw_parts_mut(ptr, 4) };
            if px[3] == 255 {
                px[0] = quotient(nr + px[0] as u32 * k, m);
                px[1] = quotient(ng + px[1] as u32 * k, m);
                px[2] = quotient(nb + px[2] as u32 * k, m);
            } else {
                blend_pix_plain(px, s.color.r, s.color.g, s.color.b, s.alpha, &mut rc);
            }
            ptr = unsafe { ptr.add(stride) };
        }
    }
}

/// Sweep one column: *spans* in draw order, clipped to rows
/// *row0*..*row1* of the image.  Writes the column's pixels in the tile
/// at *buf* (row stride *width* pixels, tile row 0 = image row *row0*).
unsafe fn sweep_column_intervals(
    buf: *mut u8,
    width: usize,
    row0: i32,
    row1: i32,
    col: i32,
    spans: &[ColumnSpan],
    sc: &mut ColumnScratch,
) {
    let height = row1;
    // Events at span ends, counting-sorted by row.
    sc.events.clear();
    sc.events.reserve(spans.len() * 2);
    for (i, s) in spans.iter().enumerate() {
        if s.y1 > s.y0 {
            sc.events.push((s.y0, i as u32, true));
            sc.events.push((s.y1, i as u32, false));
        }
    }
    if sc.events.is_empty() {
        return;
    }
    let rows = height.max(0) as usize;
    sc.counts.clear();
    sc.counts.resize(rows + 2, 0);
    for &(y, _, _) in &sc.events {
        sc.counts[y.clamp(0, height) as usize + 1] += 1;
    }
    for i in 1..sc.counts.len() {
        sc.counts[i] += sc.counts[i - 1];
    }
    sc.sorted.clear();
    sc.sorted.resize(sc.events.len(), (0, 0, false));
    for &e in &sc.events {
        let k = &mut sc.counts[e.0.clamp(0, height) as usize];
        sc.sorted[*k as usize] = e;
        *k += 1;
    }
    std::mem::swap(&mut sc.events, &mut sc.sorted);

    sc.active.clear();
    let mut i = 0usize;
    while i < sc.events.len() {
        let y = sc.events[i].0;
        // Apply every event at y before the interval starting at y:
        // spans starting at y cover it, spans ending at y do not.
        while i < sc.events.len() && sc.events[i].0 == y {
            let (_, idx, start) = sc.events[i];
            match sc.active.binary_search(&idx) {
                Ok(pos) if !start => {
                    sc.active.remove(pos);
                }
                Err(pos) if start => sc.active.insert(pos, idx),
                _ => {}
            }
            i += 1;
        }
        let next_y = if i < sc.events.len() { sc.events[i].0 } else { y };
        let (y0, y1) = (y.max(row0), next_y.min(row1));
        if y1 <= y0 || sc.active.is_empty() {
            continue;
        }
        // A fully opaque blend in the sequence makes the result
        // independent of the initial pixel: simulate only its suffix.
        let saturated = sc
            .active
            .iter()
            .rposition(|&idx| spans[idx as usize].alpha == 255 && spans[idx as usize].color.a == 255);
        sc.cache.clear();
        // A saturated interval's result is the same for every row.
        let saturated_px = saturated.map(|pos| {
            simulate_active(spans, &sc.active[pos + 1..], {
                let c = spans[sc.active[pos] as usize].color;
                [c.r, c.g, c.b, 255]
            }, &mut sc.consts)
        });
        for row in y0..y1 {
            let o = ((row - row0) as usize * width + col as usize) * 4;
            // SAFETY: (col, row) is inside the tile; see apply_column_spans.
            let px = unsafe { std::slice::from_raw_parts_mut(buf.add(o), 4) };
            let out = match saturated_px {
                Some(v) => v,
                None => {
                    let init: [u8; 4] = px.try_into().unwrap();
                    match sc.cache.iter().find(|(k, _)| *k == init) {
                        Some((_, v)) => *v,
                        None => {
                            let v = simulate_active(spans, &sc.active, init, &mut sc.consts);
                            sc.cache.push((init, v));
                            v
                        }
                    }
                }
            };
            px.copy_from_slice(&out);
        }
    }
}


/// Simulate the blends of the active spans (in draw order) over one pixel,
/// exactly as the sequential blends would.  An opaque pixel stays opaque,
/// so its blends use cached opaque-destination constants (the same
/// arithmetic as `blend_pix_plain`, tabulated per colour and alpha).
fn simulate_active(
    spans: &[ColumnSpan],
    active: &[u32],
    mut px: [u8; 4],
    consts: &mut Vec<Vec<(u32, (u32, u32, u32, u32, u64))>>,
) -> [u8; 4] {
    if px[3] != 255 {
        let mut rc = Recip::new();
        for &idx in active {
            let s = &spans[idx as usize];
            if s.alpha == 255 && s.color.a == 255 {
                px = [s.color.r, s.color.g, s.color.b, 255];
            } else {
                blend_pix_plain(&mut px, s.color.r, s.color.g, s.color.b, s.alpha, &mut rc);
            }
        }
        return px;
    }
    if consts.is_empty() {
        consts.resize_with(256, Vec::new);
    }
    for &idx in active {
        let s = &spans[idx as usize];
        if s.alpha == 255 && s.color.a == 255 {
            px = [s.color.r, s.color.g, s.color.b, 255];
            continue;
        }
        let key = u32::from_le_bytes([s.color.r, s.color.g, s.color.b, 0]);
        let slot = &mut consts[s.alpha as usize];
        let (nr, ng, nb, k, m) = match slot.iter().find(|(c, _)| *c == key) {
            Some((_, v)) => *v,
            None => {
                let v = opaque_blend_constants(&s.color, s.alpha);
                slot.push((key, v));
                v
            }
        };
        px[0] = quotient(nr + px[0] as u32 * k, m);
        px[1] = quotient(ng + px[1] as u32 * k, m);
        px[2] = quotient(nb + px[2] as u32 * k, m);
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp(color: Rgba8, covers: &[u8]) -> CoverStamp {
        CoverStamp {
            color,
            rows: vec![
                StampRow { y: 2, repeat: 0, spans: vec![(10, covers.to_vec())] },
                StampRow { y: 3, repeat: 20, spans: vec![(10, covers.to_vec())] },
                StampRow { y: 24, repeat: 0, spans: vec![(10, vec![7, 200, 7])] },
            ],
            bounds: (10, 2, 12, 24),
        }
    }

    #[test]
    fn batch_vertical_matches_sequential_stamps() {
        let stamps = [
            stamp(Rgba8::new(176, 176, 176, 255), &[14, 255, 14]),
            stamp(Rgba8::new(200, 30, 30, 128), &[90, 160, 90]),
            stamp(Rgba8::new(20, 20, 200, 90), &[255, 40, 255]),
        ];
        let offsets = [0, 1, 1, 2, 0, 3, 1, 0, 2, 2, 1, 0];
        let clip = (0, 0, 40, 30);
        for initial in [Rgba8::new(255, 255, 255, 255), Rgba8::new(10, 200, 90, 0), Rgba8::new(10, 200, 90, 77)] {
            let mut seq = RendererAgg::new(40, 30, 100.0);
            let mut batch = RendererAgg::new(40, 30, 100.0);
            for r in [&mut seq, &mut batch] {
                r.flush_clear();
                for px in r.pixf.buf.chunks_exact_mut(4) {
                    px.copy_from_slice(&[initial.r, initial.g, initial.b, initial.a]);
                }
                // a data line crossing the interior
                for x in 0..40usize {
                    let o = (13 * 40 + x) * 4;
                    r.pixf.buf[o..o + 4].copy_from_slice(&[31, 119, 180, 255]);
                }
            }
            let list: Vec<(&CoverStamp, i32)> = offsets
                .iter()
                .enumerate()
                .map(|(i, &off)| (&stamps[i % stamps.len()], off))
                .collect();
            for &(s, off) in &list {
                seq.apply_cover_stamp(s, off, 0, clip, Some((3, 24)), None);
            }
            assert!(batch.batch_vertical_stamps(&list, clip, (3, 24)));
            assert_eq!(seq.pixf.buf, batch.pixf.buf);
        }
    }
    #[test]
    fn column_spans_match_sequential_blends() {
        // Random spans in few columns over varied initial pixels.
        let mut state = 0x12345678u64;
        let mut rnd = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let colors = [
            Rgba8::new(31, 119, 180, 255),
            Rgba8::new(0, 0, 0, 255),
            Rgba8::new(255, 127, 14, 200),
            Rgba8::new(200, 30, 30, 90),
        ];
        for _ in 0..50 {
            let (w, h) = (9usize, 40i32);
            let mut columns: Vec<Vec<ColumnSpan>> = vec![Vec::new(); w];
            let _ = &columns;
            let mut seq_spans: Vec<ColumnSpan> = Vec::new();
            for _ in 0..300 {
                let col = (rnd() % w as u32) as i32;
                let y0 = (rnd() % 44) as i32 - 2;
                let y1 = y0 + (rnd() % 12) as i32;
                let s = ColumnSpan {
                    col,
                    y0: y0.max(0),
                    y1: y1.min(h),
                    color: colors[(rnd() % 4) as usize],
                    alpha: (rnd() % 256) as u8,
                };
                if s.alpha != 0 && s.y1 > s.y0 {
                    columns[col as usize].push(s);
                    seq_spans.push(s);
                }
            }
            let mut a = RendererAgg::new(w as u32, h as u32, 100.0);
            let mut b = RendererAgg::new(w as u32, h as u32, 100.0);
            for r in [&mut a, &mut b] {
                r.flush_clear();
                for (i, px) in r.pixf.buf.chunks_exact_mut(4).enumerate() {
                    px.copy_from_slice(&[(i * 37 % 256) as u8, (i * 91 % 256) as u8, 200, [255, 0, 77][i % 3]]);
                }
            }
            // Sequential: blend each span pixel by pixel in draw order.
            // (seq_spans is in the order the columns received them, which
            // per column is the draw order; columns are independent.)
            for s in &seq_spans {
                for y in s.y0..s.y1 {
                    let o = (y as usize * w + s.col as usize) * 4;
                    let px: [u8; 4] = a.pixf.buf[o..o + 4].try_into().unwrap();
                    let out = simulate_blends(px, &[(s.color, s.alpha)]);
                    a.pixf.buf[o..o + 4].copy_from_slice(&out);
                }
            }
            b.apply_column_spans(&seq_spans, 4);
            assert_eq!(a.pixf.buf, b.pixf.buf);
        }
    }
    #[test]
    fn label_band_matches_sequential_blends() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let colors = [
            Rgba8::new(0, 0, 0, 255),
            Rgba8::new(200, 30, 30, 128),
            Rgba8::new(20, 20, 200, 90),
        ];
        for _ in 0..30 {
            let (w, h) = (37usize, 23usize);
            let rect = (3i32, 2i32, 35i32, 21i32);
            let npix = ((rect.2 - rect.0) * (rect.3 - rect.1)) as usize;
            let mut offsets = vec![0u32; npix + 1];
            let mut seqs: Vec<Vec<(Rgba8, u8)>> = vec![Vec::new(); npix];
            for seq in seqs.iter_mut() {
                for _ in 0..(rnd() % 9) {
                    seq.push((colors[(rnd() % 3) as usize], (rnd() % 256) as u8));
                }
            }
            for i in 0..npix {
                offsets[i + 1] = offsets[i] + seqs[i].len() as u32;
            }
            let init = |r: &mut RendererAgg| {
                r.flush_clear();
                for (i, px) in r.pixf.buf.chunks_exact_mut(4).enumerate() {
                    px.copy_from_slice(&[(i * 37 % 256) as u8, (i * 91 % 256) as u8, 200, [255, 0, 77][i % 3]]);
                }
            };
            // Multi-colour band.
            let packed: Vec<u64> = seqs
                .iter()
                .flatten()
                .map(|(c, a)| {
                    c.r as u64 | (c.g as u64) << 8 | (c.b as u64) << 16 | (c.a as u64) << 24 | (*a as u64) << 32
                })
                .collect();
            let mut a = RendererAgg::new(w as u32, h as u32, 100.0);
            let mut b = RendererAgg::new(w as u32, h as u32, 100.0);
            init(&mut a);
            init(&mut b);
            for (i, seq) in seqs.iter().enumerate() {
                let x = rect.0 as usize + i % (rect.2 - rect.0) as usize;
                let y = rect.1 as usize + i / (rect.2 - rect.0) as usize;
                let o = (y * w + x) * 4;
                let px: [u8; 4] = a.pixf.buf[o..o + 4].try_into().unwrap();
                let out = simulate_blends(px, seq);
                a.pixf.buf[o..o + 4].copy_from_slice(&out);
            }
            b.apply_label_band_multi(rect, &offsets, &packed);
            assert_eq!(a.pixf.buf, b.pixf.buf);
            // Single-colour band (first colour only).
            let alphas: Vec<u8> = seqs.iter().flatten().map(|(_, a)| *a).collect();
            let mut a = RendererAgg::new(w as u32, h as u32, 100.0);
            let mut b = RendererAgg::new(w as u32, h as u32, 100.0);
            init(&mut a);
            init(&mut b);
            for (i, seq) in seqs.iter().enumerate() {
                let x = rect.0 as usize + i % (rect.2 - rect.0) as usize;
                let y = rect.1 as usize + i / (rect.2 - rect.0) as usize;
                let o = (y * w + x) * 4;
                let px: [u8; 4] = a.pixf.buf[o..o + 4].try_into().unwrap();
                let single: Vec<(Rgba8, u8)> = seq.iter().map(|(_, a)| (colors[0], *a)).collect();
                let out = simulate_blends(px, &single);
                a.pixf.buf[o..o + 4].copy_from_slice(&out);
            }
            b.apply_label_band(rect, &offsets, &alphas, colors[0]);
            assert_eq!(a.pixf.buf, b.pixf.buf);
        }
    }
}
