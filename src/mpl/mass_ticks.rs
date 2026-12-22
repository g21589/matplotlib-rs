//! Drawing the ticks of an axis that has very many of them.
//!
//! The ticks of an axis mostly look the same, so with hundreds or thousands
//! of them, drawing each on its own rasterizes the same grid line, tick mark
//! and digits again and again, over the same few pixels.  On an Agg canvas,
//! an axis with at least `MIN_TICKS` ticks draws them from parts that are
//! rasterized once:
//!
//! * a grid line is a [`CoverStamp`], replayed at whole-pixel offsets.  Where
//!   no tick mark or label reaches, the grid lines are drawn first, each
//!   column (or row) of pixels taking the blends of all of them in one pass;
//! * a tick mark is a [`MarkerStamp`];
//! * a label is laid out once per text ([`LabelTemplate`]), and its glyphs
//!   once per subpixel position.  When the labels touch neither grid lines
//!   nor tick marks, each pixel under them takes its blends in one pass.
//!
//! Every pixel gets the same blends in the same order as from `Tick::draw`,
//! so the image is the same.  Parts that cannot be drawn this way (rotated
//! labels, ticks that differ from each other, path effects, ...) are drawn by
//! their artists, in their place in the order.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::artist::{ClipBoxSpec, ClipCtx, GcState, Lock, Shared, TSpec, TransCtx, Which};
use super::axis::{Axis, Tick};
use super::fonts::{resolve_font, ResolvedFont};
use super::lines::Line2D;
use super::renderer::{collect_missing_glyphs, GlyphDraw, GlyphMap, GlyphStamp, GlyphStamps, Renderer};
use super::text::Text;
use super::transforms::{Bbox, Transform};
use crate::agg::pixfmt::{mult_cover, Rgba8};
use crate::agg::TransAffine;
use crate::backend::renderer_agg::{CoverStamp, MarkerStamp};
use crate::pool;

/// Axes with fewer ticks draw each tick on its own.
pub(super) const MIN_TICKS: usize = 256;
/// Texts and glyph images kept from one draw to the next, per label style.
const MAX_TEMPLATES: usize = 32768;
const MAX_GLYPHS: usize = 8192;
/// Label styles kept (major and minor, on both sides).
const MAX_STYLES: usize = 4;

/// The largest rectangle of pixels around labels drawn pixel by pixel (labels
/// on both sides of a large canvas would take much memory).
const MAX_LABEL_PIXELS: i64 = 1 << 20;

/// (x0, y0, x1, y1) in buffer pixels, the end excluded.
type Rect = (i32, i32, i32, i32);
/// The indices of the major and of the minor ticks to draw.
type Selection = (Vec<usize>, Vec<usize>);

/// The layout of a label, relative to its position.
struct LabelTemplate {
    bbox: Bbox,
    line_xy: (f64, f64),
    glyphs: Arc<[GlyphDraw]>,
}

/// What is kept of the labels of one style.
struct LabelStyle {
    /// a label of the style, and the dpi and rcParams it was laid out with
    rep: Text,
    dpi: u64,
    rc_version: u64,
    /// (held weakly: an evicted font is not kept in memory)
    font: Weak<ResolvedFont>,
    templates: HashMap<String, Arc<LabelTemplate>>,
    glyphs: Arc<GlyphMap>,
}

/// The label layouts and glyph images of an axis, kept between draws.
#[derive(Default)]
pub(super) struct LabelCache(Vec<LabelStyle>);

impl std::fmt::Debug for LabelCache {
    /// (nothing that changes: this is no part of the state of the axis)
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LabelCache")
    }
}

impl LabelCache {
    /// The entry for labels like *rep*, made if there is none.
    fn style(&mut self, rep: &Text, dpi: f64, font: &Arc<ResolvedFont>) -> &mut LabelStyle {
        let (dpi, rc_version) = (dpi.to_bits(), super::rc::rc_version());
        let found = self.0.iter().position(|s| {
            s.dpi == dpi && s.rc_version == rc_version && s.font.as_ptr() == Arc::as_ptr(font) && same_text_style(&s.rep, rep)
        });
        let i = found.unwrap_or_else(|| {
            if self.0.len() >= MAX_STYLES {
                self.0.remove(0);
            }
            self.0.push(LabelStyle {
                rep: rep.clone(),
                dpi,
                rc_version,
                font: Arc::downgrade(font),
                templates: HashMap::new(),
                glyphs: Arc::default(),
            });
            self.0.len() - 1
        });
        &mut self.0[i]
    }
}

/// How a part (the grid lines, say) of a set of ticks is drawn.
enum Part<T> {
    /// it is invisible
    Skip,
    /// by the artist of each tick
    Artists,
    Stamps(T),
}

struct GridPlan {
    stamp: CoverStamp,
    /// how far to move the stamp for each tick, across the line; None for
    /// a line off the canvas
    offsets: Vec<Option<i32>>,
    clip: Rect,
    /// the rows (or columns) where the stamp is the same all along
    interior: Option<(i32, i32)>,
}

struct MarkPlan {
    stamp: MarkerStamp,
    cliprect: Option<[f64; 4]>,
    points: Vec<(i32, i32)>,
}

struct LabelPlan {
    gc: GcState,
    rep: Text,
    font: Arc<ResolvedFont>,
    glyphs: Arc<GlyphMap>,
    /// the position of each label, and its layout unless its text is empty
    labels: Vec<((f64, f64), Option<Arc<LabelTemplate>>)>,
}

impl LabelPlan {
    /// As `Axis::ticklabel_bboxes` collects them.
    fn bboxes(&self) -> Vec<Bbox> {
        if !self.rep.base.in_layout {
            return Vec::new();
        }
        let bbox = |((x, y), t): &((f64, f64), Option<Arc<LabelTemplate>>)| match t {
            Some(t) => t.bbox.translated(*x, *y),
            None => Bbox::from_bounds(*x, *y, 0.0, 0.0),
        };
        self.labels.iter().map(bbox).collect()
    }
}

/// The major or the minor ticks.
struct SetPlan {
    major: bool,
    indices: Vec<usize>,
    grid: Part<GridPlan>,
    marks: [Part<MarkPlan>; 2],
    labels: [Part<LabelPlan>; 2],
}

pub(super) struct TickPlan {
    sets: Vec<SetPlan>,
    /// the rows (x axis) or columns (y axis) whose grid lines can be drawn
    /// before everything else
    interior: Option<(i32, i32)>,
}

impl TickPlan {
    /// `Axis::ticklabel_bboxes`, unless some labels have no layout here.
    pub(super) fn label_bboxes(&self) -> Option<(Vec<Bbox>, Vec<Bbox>)> {
        let mut out = [Vec::new(), Vec::new()];
        for set in &self.sets {
            for (part, out) in set.labels.iter().zip(&mut out) {
                match part {
                    Part::Skip => {}
                    Part::Artists => return None,
                    Part::Stamps(l) => out.extend(l.bboxes()),
                }
            }
        }
        let [b1, b2] = out;
        Some((b1, b2))
    }
}

/// Whether two lines are drawn the same but for their data.
fn same_line_style(a: &Line2D, b: &Line2D) -> bool {
    let (ab, bb) = (&a.base, &b.base);
    let (am, bm) = (&a.marker, &b.marker);
    ab.visible == bb.visible
        && ab.alpha == bb.alpha
        && ab.clip_on == bb.clip_on
        && ab.clip_box == bb.clip_box
        && ab.clip_path.is_none() == bb.clip_path.is_none()
        && ab.snap == bb.snap
        && ab.sketch == bb.sketch
        && ab.transform == bb.transform
        && ab.path_effects.is_none() == bb.path_effects.is_none()
        && a.linewidth == b.linewidth
        && a.linestyle == b.linestyle
        && a.dash_pattern == b.dash_pattern
        && a.color == b.color
        && a.gapcolor == b.gapcolor
        && a.markersize == b.markersize
        && a.markevery.is_none() == b.markevery.is_none()
        && a.antialiased == b.antialiased
        && a.markeredgecolor == b.markeredgecolor
        && a.markeredgewidth == b.markeredgewidth
        && a.markerfacecolor == b.markerfacecolor
        && a.markerfacecoloralt == b.markerfacecoloralt
        && a.dash_capstyle == b.dash_capstyle
        && a.solid_capstyle == b.solid_capstyle
        && a.dash_joinstyle == b.dash_joinstyle
        && a.solid_joinstyle == b.solid_joinstyle
        && a.drawstyle == b.drawstyle
        && am.fillstyle == bm.fillstyle
        && am.user_transform == bm.user_transform
        && am.user_capstyle == bm.user_capstyle
        && am.user_joinstyle == bm.user_joinstyle
        && am.path == bm.path
        && am.transform == bm.transform
        && am.alt_path == bm.alt_path
        && am.snap_threshold == bm.snap_threshold
        && am.joinstyle == bm.joinstyle
        && am.capstyle == bm.capstyle
        && am.filled == bm.filled
        && am.is_nothing == bm.is_nothing
        && am.is_pixel == bm.is_pixel
}

/// Whether two texts are laid out and drawn the same but for their position
/// and string.
fn same_text_style(a: &Text, b: &Text) -> bool {
    let (ab, bb) = (&a.base, &b.base);
    ab.visible == bb.visible
        && ab.alpha == bb.alpha
        && ab.clip_on == bb.clip_on
        && ab.clip_box == bb.clip_box
        && ab.clip_path.is_none() == bb.clip_path.is_none()
        && ab.snap == bb.snap
        && ab.transform == bb.transform
        && ab.in_layout == bb.in_layout
        && ab.path_effects.is_none() == bb.path_effects.is_none()
        && a.color == b.color
        && a.fontproperties == b.fontproperties
        && a.usetex == b.usetex
        && a.parse_math == b.parse_math
        && a.wrap == b.wrap
        && a.va == b.va
        && a.ha == b.ha
        && a.multialignment == b.multialignment
        && a.rotation == b.rotation
        && a.transform_rotates_text == b.transform_rotates_text
        && a.linespacing == b.linespacing
        && a.rotation_mode == b.rotation_mode
        && a.antialiased == b.antialiased
        && a.bbox_patch.is_none() == b.bbox_patch.is_none()
}

/// Whether *t* calls into Python, which the threads of the pool must not
/// (the thread waiting for them may hold the GIL).
fn uses_python(t: &Transform) -> bool {
    use super::transforms::ScaleTransform::Custom;
    match t {
        Transform::Affine(_) => false,
        Transform::Separable(x, y) => [x, y].into_iter().any(|s| matches!(s, Some(Custom { .. }))),
        Transform::Composite(a, b) | Transform::Blended(a, b) => uses_python(a) || uses_python(b),
    }
}

/// `f(k, &ticks[indices[k]])` for every k, in parallel; whether all are true.
fn all_ticks(ticks: &[Tick], indices: &[usize], f: impl Fn(usize, &Tick) -> bool + Sync) -> bool {
    let ok = AtomicBool::new(true);
    let pieces: Vec<(usize, &[usize])> = indices.chunks(512).enumerate().map(|(i, c)| (i * 512, c)).collect();
    pool::for_each(pool::threads(), pieces, |(first, piece)| {
        for (k, &i) in piece.iter().enumerate() {
            if !ok.load(Ordering::Relaxed) {
                return;
            }
            if !f(first + k, &ticks[i]) {
                ok.store(false, Ordering::Relaxed);
            }
        }
    });
    ok.into_inner()
}

/// `Tick::update` of each tick with its location and label; whether any of
/// them changed.
pub(super) fn update_all(ticks: &mut [Tick], locs: &[f64], labels: &[String]) -> bool {
    let changed = AtomicBool::new(false);
    let threads = if locs.len() < 4 * MIN_TICKS { 1 } else { pool::threads() };
    let pieces = ticks.chunks_mut(512).zip(locs.chunks(512).zip(labels.chunks(512))).collect();
    pool::for_each(threads, pieces, |(ticks, (locs, labels))| {
        for (t, (&loc, label)) in ticks.iter_mut().zip(locs.iter().zip(labels)) {
            if t.update(loc, label) {
                changed.store(true, Ordering::Relaxed);
            }
        }
    });
    changed.into_inner()
}

fn overlap(a: Rect, b: Rect) -> bool {
    a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
}

fn union(a: Option<Rect>, b: Rect) -> Rect {
    a.map_or(b, |a| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))
}

impl Axis {
    fn tick_slice(&self, major: bool) -> &[Tick] {
        if major { &self.major_ticks } else { &self.minor_ticks }.as_deref().unwrap_or(&[])
    }

    /// `ticklabel_bboxes` for very many ticks; None if it has to be done tick
    /// by tick.
    pub(super) fn mass_label_bboxes(&self, sel: &Selection, renderer: &Renderer, tc: &TransCtx) -> Option<(Vec<Bbox>, Vec<Bbox>)> {
        if sel.0.len() + sel.1.len() < MIN_TICKS || renderer.foreign.is_some() {
            return None;
        }
        let mut out = [Vec::new(), Vec::new()];
        for (major, indices) in [(true, &sel.0), (false, &sel.1)] {
            if indices.is_empty() {
                continue;
            }
            for (side, out) in out.iter_mut().enumerate() {
                match self.plan_labels(renderer, tc, self.tick_slice(major), indices, side) {
                    Part::Skip => {}
                    Part::Artists => return None,
                    Part::Stamps(l) => out.extend(l.bboxes()),
                }
            }
        }
        let [b1, b2] = out;
        Some((b1, b2))
    }

    /// How to draw the selected ticks, if there are very many.
    pub(super) fn plan_mass_ticks(&self, renderer: &Renderer, tc: &TransCtx, clip: &ClipCtx, sel: &Selection) -> Option<TickPlan> {
        if sel.0.len() + sel.1.len() < MIN_TICKS || renderer.foreign.is_some() || renderer.disabled || renderer.effects.is_some() {
            return None;
        }
        let mut sets = Vec::new();
        for (major, indices) in [(true, &sel.0), (false, &sel.1)] {
            if indices.is_empty() {
                continue;
            }
            let ticks = self.tick_slice(major);
            if !indices.iter().all(|&i| ticks[i].visible && ticks[i].loc.is_finite()) {
                return None;
            }
            sets.push(SetPlan {
                major,
                grid: self.plan_grid(renderer, tc, clip, ticks, indices),
                marks: [0, 1].map(|side| self.plan_marks(renderer, tc, clip, ticks, indices, side)),
                labels: [0, 1].map(|side| self.plan_labels(renderer, tc, ticks, indices, side)),
                indices: indices.clone(),
            });
        }
        let interior = self.grid_interior(renderer, &sets);
        Some(TickPlan { sets, interior })
    }

    /// (x, y) of a tick at *loc* across the axis and *along* it.
    fn point(&self, loc: f64, along: f64) -> [f64; 2] {
        if self.is_x { [loc, along] } else { [along, loc] }
    }

    fn plan_grid(&self, renderer: &Renderer, tc: &TransCtx, clip: &ClipCtx, ticks: &[Tick], indices: &[usize]) -> Part<GridPlan> {
        let rep = ticks[indices[0]].gridline.lk().clone();
        if !rep.base.visible {
            return if all_ticks(ticks, indices, |_, t| !t.gridline.lk().base.visible) { Part::Skip } else { Part::Artists };
        }
        let own_transform = matches!(
            (self.is_x, &rep.base.transform),
            (true, TSpec::XAxis(Which::Grid)) | (false, TSpec::YAxis(Which::Grid))
        );
        let transform = tc.resolve(&rep.base.transform);
        if !own_transform
            || uses_python(&transform)
            || rep.linestyle == "None"
            || rep.linewidth <= 0.0
            || rep.gapcolor.is_some()
            || rep.draws_markers()
            || !rep.has_default_drawstyle()
            || rep.base.clip_path.is_some()
            || rep.base.sketch.is_some()
            || rep.base.path_effects.is_some()
        {
            return Part::Artists;
        }
        let same = |_: usize, t: &Tick| {
            let g = t.gridline.lk();
            let (across, along) = if self.is_x { (&g.xorig, &g.yorig) } else { (&g.yorig, &g.xorig) };
            same_line_style(&g, &rep) && across[..] == [t.loc] && along[..] == [0.0, 1.0]
        };
        if !all_ticks(ticks, indices, same) {
            return Part::Artists;
        }
        let agg = &renderer.agg;
        let affine = TransAffine::from_matrix(&transform.get_affine());
        // the ends of the line of each tick, in the buffer: (across, along)
        let ends = |i: usize| {
            [0.0, 1.0].map(|along| {
                let [x, y] = self.point(ticks[i].loc, along);
                let (x, y) = transform.transform_non_affine(x, y);
                let (x, y) = agg.agg_point(&affine, [x, y]);
                if self.is_x { (x, y) } else { (y, x) }
            })
        };
        let along = ends(indices[0]).map(|e| e.1);
        let size = f64::from(if self.is_x { agg.width } else { agg.height });
        let mut across = Vec::with_capacity(indices.len());
        for &i in indices {
            let [a, b] = ends(i);
            if a.0 != b.0 || !a.0.is_finite() || [a.1, b.1] != along {
                return Part::Artists;
            }
            across.push(a.0);
        }
        // The line in the middle of the canvas is the stamp: it must be whole.
        let distance = |a: f64| (a - size / 2.0).abs();
        let k = (0..across.len()).min_by(|&a, &b| distance(across[a]).total_cmp(&distance(across[b]))).unwrap();
        let mut gc = rep.stroke_gc(clip).to_agg();
        let reach = gc.linewidth * agg.dpi / 72.0 + 2.0;
        if distance(across[k]) + reach > size / 2.0 {
            return Part::Artists;
        }
        let clip = agg.clip_buffer_rect(gc.cliprect);
        if let Some([x0, y0, x1, y1]) = &mut gc.cliprect {
            if self.is_x {
                (*x0, *x1) = (0.0, size);
            } else {
                (*y0, *y1) = (0.0, size);
            }
        }
        let snaps = gc.snap_mode != crate::backend::path_converters::SnapMode::False;
        let mut offsets = Vec::with_capacity(across.len());
        for &a in &across {
            // (`PathClipper` drops the lines more than a pixel off the canvas)
            offsets.push(if a < -1.0 || a > size + 1.0 {
                None
            } else if snaps {
                Some(((a + 0.5).floor() - (across[k] + 0.5).floor()) as i32)
            } else {
                let offset = (a - across[k]).round();
                if a != across[k] + offset || a - offset != across[k] {
                    return Part::Artists;
                }
                Some(offset as i32)
            });
        }
        let line = [0.0, 1.0].map(|along| {
            let [x, y] = self.point(ticks[indices[k]].loc, along);
            let (x, y) = transform.transform_non_affine(x, y);
            [x, y]
        });
        match agg.record_cover_stamp(&gc, &line, &affine) {
            Some(stamp) if !stamp.is_empty() => {
                let interior = stamp.interior_range(self.is_x);
                Part::Stamps(GridPlan { stamp, offsets, clip, interior })
            }
            _ => Part::Artists,
        }
    }

    fn plan_marks(&self, renderer: &Renderer, tc: &TransCtx, clip: &ClipCtx, ticks: &[Tick], indices: &[usize], side: usize) -> Part<MarkPlan> {
        let line = |t: &Tick| -> Shared<Line2D> { if side == 0 { t.tick1line.clone() } else { t.tick2line.clone() } };
        let rep = line(&ticks[indices[0]]).lk().clone();
        if !rep.base.visible {
            return if all_ticks(ticks, indices, |_, t| !line(t).lk().base.visible) { Part::Skip } else { Part::Artists };
        }
        let own_transform = matches!(
            (self.is_x, side, &rep.base.transform),
            (true, 0, TSpec::XAxis(Which::Tick1))
                | (true, 1, TSpec::XAxis(Which::Tick2))
                | (false, 0, TSpec::YAxis(Which::Tick1))
                | (false, 1, TSpec::YAxis(Which::Tick2))
        );
        let transform = tc.resolve(&rep.base.transform);
        if !own_transform
            || uses_python(&transform)
            || rep.linestyle != "None"
            || rep.markevery.is_some()
            || rep.marker.alt_path.is_some()
            || rep.base.clip_path.is_some()
            || rep.base.sketch.is_some()
            || rep.base.path_effects.is_some()
        {
            return Part::Artists;
        }
        let end = side as f64;
        let same = |_: usize, t: &Tick| {
            let l = line(t);
            let l = l.lk();
            let [x, y] = self.point(t.loc, end);
            same_line_style(&l, &rep) && l.xorig[..] == [x] && l.yorig[..] == [y]
        };
        if !all_ticks(ticks, indices, same) {
            return Part::Artists;
        }
        if !rep.draws_markers() {
            return Part::Skip;
        }
        let agg = &renderer.agg;
        let affine = TransAffine::from_matrix(&transform.get_affine());
        let mut points = Vec::with_capacity(indices.len());
        for &i in indices {
            let [x, y] = self.point(ticks[i].loc, end);
            let (x, y) = transform.transform_non_affine(x, y);
            if !(x.is_finite() && y.is_finite()) {
                return Part::Artists;
            }
            points.push(agg.marker_position(&affine, [x, y]));
        }
        let plan = rep.marker_plan(renderer, clip);
        let gc = plan.gc.to_agg();
        let face = plan.gc.face(Some(plan.face), false);
        let stamp = agg.prepare_markers(&gc, &rep.marker.path, &TransAffine::from_matrix(&plan.trans), face);
        Part::Stamps(MarkPlan { stamp, cliprect: gc.cliprect, points })
    }

    fn plan_labels(&self, renderer: &Renderer, tc: &TransCtx, ticks: &[Tick], indices: &[usize], side: usize) -> Part<LabelPlan> {
        let label = |t: &Tick| -> Shared<Text> { if side == 0 { t.label1.clone() } else { t.label2.clone() } };
        let mut rep = label(&ticks[indices[0]]).lk().clone();
        // (the copies kept of it must not keep the Python text)
        rep.owner = None;
        if !rep.base.visible {
            return if all_ticks(ticks, indices, |_, t| !label(t).lk().base.visible) { Part::Skip } else { Part::Artists };
        }
        let own_transform = matches!(
            (self.is_x, side, &rep.base.transform),
            (true, 0, TSpec::XText1(_)) | (true, 1, TSpec::XText2(_)) | (false, 0, TSpec::YText1(_)) | (false, 1, TSpec::YText2(_))
        );
        let transform = tc.resolve(&rep.base.transform);
        if !own_transform
            || uses_python(&transform)
            || rep.rotation != 0.0
            || rep.usetex
            || rep.wrap
            || rep.bbox_patch.is_some()
            || rep.base.clip_path.is_some()
            || (rep.base.clip_on && rep.base.clip_box != ClipBoxSpec::None)
            || rep.base.path_effects.is_some()
            || renderer.dpi != tc.dpi
        {
            return Part::Artists;
        }
        let Some(font) = resolve_font(&rep.fontproperties) else { return Part::Artists };
        let end = side as f64;
        let mut cache = self.label_cache.lock().unwrap_or_else(|e| e.into_inner());
        let style = cache.style(&rep, tc.dpi, &font);
        // The layouts there are, and the texts without one.
        type Found = (Vec<Option<Arc<LabelTemplate>>>, Vec<(usize, String)>);
        let pieces: Vec<&[usize]> = indices.chunks(512).collect();
        let found: Vec<Mutex<Option<Found>>> = pieces.iter().map(|_| Mutex::new(None)).collect();
        let templates = &style.templates;
        pool::for_each(pool::threads(), (0..pieces.len()).collect(), |p| {
            let mut out: Found = (Vec::with_capacity(pieces[p].len()), Vec::new());
            for (k, &i) in pieces[p].iter().enumerate() {
                let t = label(&ticks[i]);
                let t = t.lk();
                let same = same_text_style(&t, &rep) && [t.x, t.y] == self.point(ticks[i].loc, end);
                if !same || t.text.contains(['\n', '$']) {
                    return;
                }
                let template = templates.get(&t.text).cloned();
                if template.is_none() && !t.text.is_empty() {
                    out.1.push((p * 512 + k, t.text.clone()));
                }
                out.0.push(template);
            }
            *found[p].lock().unwrap() = Some(out);
        });
        let mut layouts = Vec::with_capacity(indices.len());
        let mut missing = Vec::new();
        for f in found {
            let Some((t, m)) = f.into_inner().unwrap() else { return Part::Artists };
            layouts.extend(t);
            missing.extend(m);
        }
        if !missing.is_empty() {
            if style.templates.len() + missing.len() > MAX_TEMPLATES {
                style.templates.clear();
            }
            let mut texts: Vec<&str> = missing.iter().map(|(_, s)| s.as_str()).collect();
            texts.sort_unstable();
            texts.dedup();
            let Some(made) = lay_out(&rep, &font, tc, &texts) else { return Part::Artists };
            style.templates.extend(texts.iter().map(|s| s.to_string()).zip(made));
            for (k, s) in &missing {
                layouts[*k] = Some(style.templates[s].clone());
            }
        }
        let glyphs = style.glyphs.clone();
        drop(cache);
        let mut labels = Vec::with_capacity(indices.len());
        for (&i, t) in indices.iter().zip(layouts) {
            let [x, y] = self.point(ticks[i].loc, end);
            let (x, y) = transform.transform_point(x, y);
            if !(x.is_finite() && y.is_finite()) {
                return Part::Artists;
            }
            labels.push(((x, y), t));
        }
        let mut gc = GcState::default();
        gc.set_foreground(rep.color);
        gc.set_alpha(rep.base.alpha);
        gc.antialiased = rep.antialiased;
        gc.snap = rep.base.snap;
        Part::Stamps(LabelPlan { gc, rep, font, glyphs, labels })
    }

    /// The rows (x axis) or columns (y axis) where all grid lines are the
    /// same all along and that no tick mark or label reaches.
    fn grid_interior(&self, renderer: &Renderer, sets: &[SetPlan]) -> Option<(i32, i32)> {
        let mut clip = None;
        let (mut lo, mut hi) = (i32::MIN, i32::MAX);
        for set in sets {
            match &set.grid {
                Part::Skip => {}
                Part::Artists => return None,
                Part::Stamps(g) => {
                    let (a, b) = g.interior?;
                    (lo, hi) = (lo.max(a), hi.min(b));
                    if *clip.get_or_insert(g.clip) != g.clip {
                        return None;
                    }
                }
            }
        }
        clip?;
        // Leave out the rows (columns) [a, b), at one end of what is left.
        let mut leave_out = |a: i32, b: i32| {
            if a - lo > hi - b {
                hi = hi.min(a);
            } else {
                lo = lo.max(b);
            }
        };
        for set in sets {
            for mark in &set.marks {
                match mark {
                    Part::Skip => {}
                    Part::Artists => return None,
                    Part::Stamps(m) => {
                        if let Some(r) = m.rect(renderer) {
                            if self.is_x { leave_out(r.1, r.3) } else { leave_out(r.0, r.2) }
                        }
                    }
                }
            }
            for label in &set.labels {
                match label {
                    Part::Skip => {}
                    Part::Artists => return None,
                    Part::Stamps(l) => {
                        // (glyphs stay within a pixel or so of the ink box
                        // measured by the layout: allow for the font size)
                        let pad = l.rep.fontproperties.size * renderer.dpi / 72.0 + 2.0;
                        for ((x, y), t) in &l.labels {
                            let Some(t) = t else { continue };
                            let b = t.bbox.translated(*x, *y);
                            let (a, b) = if self.is_x { (renderer.height - b.y1, renderer.height - b.y0) } else { (b.x0, b.x1) };
                            leave_out((a - pad).floor() as i32, (b + pad).ceil() as i32);
                        }
                    }
                }
            }
        }
        (hi.checked_sub(lo)? >= 8).then_some((lo, hi))
    }

    /// Draw the selected ticks, as `Tick::draw` of each.
    pub(super) fn draw_mass_ticks(&self, plan: &TickPlan, renderer: &mut Renderer, tc: &TransCtx, clip: &ClipCtx) {
        if let Some(stamp) = &renderer.draw_stamp {
            for set in &plan.sets {
                let ticks = self.tick_slice(set.major);
                for (side, part) in set.labels.iter().enumerate() {
                    if !matches!(part, Part::Artists) {
                        for &i in &set.indices {
                            if side == 0 { &ticks[i].label1 } else { &ticks[i].label2 }.lk().drawn.set(stamp);
                        }
                    }
                }
            }
        }
        if let Some(interior) = plan.interior {
            let mut lines = Vec::new();
            let mut rect = None;
            for set in &plan.sets {
                if let Part::Stamps(g) = &set.grid {
                    rect = Some(g.clip);
                    lines.extend(g.offsets.iter().flatten().map(|&o| (&g.stamp, o)));
                }
            }
            if let Some(rect) = rect {
                renderer.agg.apply_parallel_stamps(&lines, self.is_x, rect, interior);
            }
        }
        let labels = self.label_blends(plan, renderer);
        for set in &plan.sets {
            let ticks = self.tick_slice(set.major);
            for (k, &i) in set.indices.iter().enumerate() {
                let tick = &ticks[i];
                match &set.grid {
                    Part::Skip => {}
                    Part::Artists => tick.gridline.lk().draw(renderer, tc, clip, None, false),
                    Part::Stamps(g) => {
                        if let Some(offset) = g.offsets[k] {
                            // all of the line but what is drawn already
                            let (a, b) = plan.interior.unwrap_or((i32::MAX, i32::MAX));
                            let (x0, y0, x1, y1) = g.clip;
                            let (at, rects) = if self.is_x {
                                ((offset, 0), [(x0, y0, x1, y1.min(a)), (x0, y0.max(b), x1, y1)])
                            } else {
                                ((0, offset), [(x0, y0, x1.min(a), y1), (x0.max(b), y0, x1, y1)])
                            };
                            for r in rects {
                                renderer.agg.apply_cover_stamp(&g.stamp, at, r);
                            }
                        }
                    }
                }
                for (mark, line) in set.marks.iter().zip([&tick.tick1line, &tick.tick2line]) {
                    match mark {
                        Part::Skip => {}
                        Part::Artists => line.lk().draw(renderer, tc, clip, None, false),
                        Part::Stamps(m) => renderer.agg.stamp_marker(&m.stamp, m.points[k], m.cliprect),
                    }
                }
                if labels.is_some() {
                    continue;
                }
                for (label, text) in set.labels.iter().zip([&tick.label1, &tick.label2]) {
                    match label {
                        Part::Skip => {}
                        Part::Artists => text.lk().draw(renderer, tc, clip),
                        Part::Stamps(l) => {
                            if let ((x, y), Some(t)) = &l.labels[k] {
                                let (x, y) = (t.line_xy.0 + x, renderer.height - (t.line_xy.1 + y));
                                renderer.draw_text_glyphs_and_boxes(&l.gc, x, y, 0.0, &l.font.fonts, &t.glyphs, &[]);
                            }
                        }
                    }
                }
            }
        }
        if let Some(b) = labels {
            renderer.agg.apply_pixel_blends(b.rect, &b.starts, &b.blends, &b.colors);
        }
    }

    /// The blends of all the labels, pixel by pixel, if they can be drawn
    /// after everything else: they touch no grid line and no tick mark.
    fn label_blends(&self, plan: &TickPlan, renderer: &Renderer) -> Option<LabelBlends> {
        let mut plans: Vec<&LabelPlan> = Vec::new();
        let mut colors: Vec<Rgba8> = Vec::new();
        /// A label: its plan and colour (indices), position and layout.
        struct Entry<'a>(usize, u8, (f64, f64), &'a LabelTemplate);
        let mut entries: Vec<Entry> = Vec::new();
        for set in &plan.sets {
            let first = plans.len();
            for part in &set.labels {
                match part {
                    Part::Skip => {}
                    Part::Artists => return None,
                    Part::Stamps(l) => plans.push(l),
                }
            }
            for l in &plans[first..] {
                colors.push(l.gc.to_agg().color.to_rgba8());
            }
            // (in the order of the ticks, and of the labels of a tick)
            for k in 0..set.indices.len() {
                for (p, l) in plans.iter().enumerate().skip(first) {
                    if let ((x, y), Some(t)) = &l.labels[k] {
                        let at = (t.line_xy.0 + x, renderer.height - (t.line_xy.1 + y));
                        entries.push(Entry(p, p as u8, at, t));
                    }
                }
            }
        }
        if entries.len() < MIN_TICKS {
            return None;
        }
        // The glyph images and where they go, piece by piece in order.
        struct Glyph(u8, i32, i32, Arc<GlyphStamp>);
        struct Piece {
            glyphs: Vec<Glyph>,
            rect: Option<Rect>,
            new: Vec<GlyphMap>,
        }
        let threads = crate::backend::renderer_agg::collection_threads();
        let pieces: Vec<&[Entry]> = entries.chunks(entries.len().div_ceil(threads)).collect();
        let placed: Vec<Mutex<Option<Piece>>> = pieces.iter().map(|_| Mutex::new(None)).collect();
        pool::for_each(threads, (0..pieces.len()).collect(), |p| {
            let mut stamps: Vec<GlyphStamps> = plans
                .iter()
                .map(|l| GlyphStamps::new(renderer, &l.font, l.rep.antialiased, &l.glyphs))
                .collect();
            let mut out = Piece { glyphs: Vec::new(), rect: None, new: Vec::new() };
            for Entry(plan, color, (x, y), t) in pieces[p] {
                for gl in t.glyphs.iter() {
                    if let Some((stamp, left, top)) = stamps[*plan].get(gl, *x, *y) {
                        let (w, h) = (stamp.bm.width as i32, stamp.bm.rows as i32);
                        out.rect = Some(union(out.rect, (left, top, left + w, top + h)));
                        out.glyphs.push(Glyph(*color, left, top, stamp));
                    }
                }
            }
            out.new = stamps.into_iter().map(GlyphStamps::into_new).collect();
            *placed[p].lock().unwrap() = Some(out);
        });
        let mut placed: Vec<Piece> = placed.into_iter().map(|p| p.into_inner().unwrap().unwrap()).collect();
        for (i, l) in plans.iter().enumerate() {
            let new: Vec<GlyphMap> = placed.iter_mut().map(|p| std::mem::take(&mut p.new[i])).collect();
            self.keep_glyphs(l, new);
        }
        let rect = placed.iter().filter_map(|p| p.rect).fold(None, |a, r| Some(union(a, r)))?;
        let (w, h) = (renderer.agg.width as i32, renderer.agg.height as i32);
        let rect = (rect.0.max(0), rect.1.max(0), rect.2.min(w), rect.3.min(h));
        if rect.2 <= rect.0 || rect.3 <= rect.1 {
            return Some(LabelBlends { rect: (0, 0, 0, 0), starts: vec![0], blends: Vec::new(), colors });
        }
        if i64::from(rect.2 - rect.0) * i64::from(rect.3 - rect.1) > MAX_LABEL_PIXELS {
            return None;
        }
        for set in &plan.sets {
            match &set.grid {
                Part::Skip => {}
                Part::Artists => return None,
                Part::Stamps(g) if overlap(rect, g.clip) => return None,
                Part::Stamps(_) => {}
            }
            for mark in &set.marks {
                match mark {
                    Part::Skip => {}
                    Part::Artists => return None,
                    Part::Stamps(m) => {
                        if m.rect(renderer).is_some_and(|r| overlap(rect, r)) {
                            return None;
                        }
                    }
                }
            }
        }
        // `f(pixel, (colour, alpha))` for each blend of a glyph.
        let width = (rect.2 - rect.0) as usize;
        let npixels = width * (rect.3 - rect.1) as usize;
        let each_blend = |Glyph(color, left, top, stamp): &Glyph, f: &mut dyn FnMut(usize, (u8, u8))| {
            for &(row, x0, x1) in &stamp.runs {
                let y = top + row;
                let (a, b) = ((left + x0).max(rect.0), (left + x1).min(rect.2));
                if y < rect.1 || y >= rect.3 || a >= b {
                    continue;
                }
                let first = row as usize * stamp.bm.width as usize;
                let covers = &stamp.bm.buffer[first + (a - left) as usize..first + (b - left) as usize];
                let pixel = (y - rect.1) as usize * width + (a - rect.0) as usize;
                for (i, &cover) in covers.iter().enumerate() {
                    let alpha = mult_cover(colors[*color as usize].a, cover);
                    if alpha != 0 {
                        f(pixel + i, (*color, alpha));
                    }
                }
            }
        };
        // Count the blends of each pixel in each piece, so that the pieces
        // can write theirs next to each other, in order.
        let counts: Vec<Mutex<Vec<u32>>> = placed.iter().map(|_| Mutex::new(vec![0; npixels])).collect();
        pool::for_each(threads, placed.iter().zip(&counts).collect(), |(piece, counts)| {
            let mut counts = counts.lock().unwrap();
            for g in &piece.glyphs {
                each_blend(g, &mut |i, _| counts[i] += 1);
            }
        });
        let mut next: Vec<Vec<u32>> = counts.into_iter().map(|c| c.into_inner().unwrap()).collect();
        let mut starts = Vec::with_capacity(npixels + 1);
        let mut total = 0u32;
        for i in 0..npixels {
            starts.push(total);
            for n in &mut next {
                total = std::mem::replace(&mut n[i], total) + total;
            }
        }
        starts.push(total);
        let mut blends = vec![(0u8, 0u8); total as usize];
        struct Out(*mut (u8, u8));
        // SAFETY: the threads write to different elements (see below).
        unsafe impl Sync for Out {}
        let out = &Out(blends.as_mut_ptr());
        pool::for_each(threads, placed.iter().zip(&mut next).collect(), |(piece, next)| {
            let out: &Out = out;
            for g in &piece.glyphs {
                each_blend(g, &mut |i, blend| {
                    // SAFETY: `next[i]` starts where the piece's blends of
                    // the pixel do and advances once for each one counted,
                    // so it stays inside `blends` and its own part of it.
                    unsafe { *out.0.add(next[i] as usize) = blend };
                    next[i] += 1;
                });
            }
        });
        Some(LabelBlends { rect, starts, blends, colors })
    }

    /// Keep the glyph images made for the labels of *plan*.
    fn keep_glyphs(&self, plan: &LabelPlan, new: Vec<GlyphMap>) {
        if new.iter().all(|n| n.is_empty()) {
            return;
        }
        let mut cache = self.label_cache.lock().unwrap_or_else(|e| e.into_inner());
        let Some(style) = cache.0.iter_mut().find(|s| Arc::ptr_eq(&s.glyphs, &plan.glyphs)) else { return };
        let mut all = (*style.glyphs).clone();
        for n in new {
            if all.len() + n.len() > MAX_GLYPHS {
                all.clear();
            }
            all.extend(n);
        }
        style.glyphs = Arc::new(all);
    }
}

/// The blends of the pixels of `rect`, row by row: those of pixel i are
/// `blends[starts[i]..starts[i + 1]]`, each an index into `colors` and an
/// alpha.
struct LabelBlends {
    rect: Rect,
    starts: Vec<u32>,
    blends: Vec<(u8, u8)>,
    colors: Vec<Rgba8>,
}

impl MarkPlan {
    /// The pixels the marks may touch, if any.
    fn rect(&self, renderer: &Renderer) -> Option<Rect> {
        let b = self.stamp.bounds()?;
        let clip = renderer.agg.marker_clip_rect(self.cliprect);
        let r = self.points.iter().fold(None, |a, &(x, y)| Some(union(a, (b.0 + x, b.1 + y, b.2 + x, b.3 + y))))?;
        let r = (r.0.max(clip.0), r.1.max(clip.1), r.2.min(clip.2), r.3.min(clip.3));
        (r.0 < r.2 && r.1 < r.3).then_some(r)
    }
}

/// The layouts of *texts* as labels like *rep*, in parallel; None if a glyph
/// is missing from the fonts (each draw then warns of it).
fn lay_out(rep: &Text, font: &Arc<ResolvedFont>, tc: &TransCtx, texts: &[&str]) -> Option<Vec<Arc<LabelTemplate>>> {
    let pieces: Vec<&[&str]> = texts.chunks(texts.len().div_ceil(pool::threads() * 4).max(32)).collect();
    let made: Vec<Mutex<Option<Vec<Arc<LabelTemplate>>>>> = pieces.iter().map(|_| Mutex::new(None)).collect();
    pool::for_each(pool::threads(), (0..pieces.len()).collect(), |p| {
        let mut renderer = Renderer::metrics_only(1.0, 1.0, tc.dpi);
        renderer.foreign = None;
        let mut label = rep.clone();
        let (out, missing) = collect_missing_glyphs(|| {
            let mut out = Vec::with_capacity(pieces[p].len());
            for s in pieces[p] {
                label.text = s.to_string();
                let layout = label.get_layout(&mut renderer, tc);
                let (clean, _) = label.preprocess_math(s);
                let glyphs = renderer.shaped(&clean, &label.fontproperties, font);
                out.push(Arc::new(LabelTemplate { bbox: layout.bbox, line_xy: layout.lines[0].xy, glyphs }));
            }
            out
        });
        if missing.is_empty() {
            *made[p].lock().unwrap() = Some(out);
        }
    });
    let mut all = Vec::with_capacity(texts.len());
    for m in made {
        all.extend(m.into_inner().unwrap()?);
    }
    Some(all)
}
