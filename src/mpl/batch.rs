//! Many artists drawn at once.
//!
//! An `ArtistBatch` keeps the lines and patches of one plotting call (the
//! components of a boxplot) as arrays instead of one handle per artist; it is
//! one child of its Axes until an artist is changed, when `explode` replaces
//! it by the artists' handles.
//!
//! `draw_run` draws consecutive lines, patches and batches of an Axes.  When
//! the renderer is the Agg one and their `draw` only makes plain `draw_path`
//! and `draw_markers` calls, these are handed over together
//! (`RendererAgg::draw_artists`) to be rasterized on several threads; the
//! image is the same as when each artist draws itself.

use std::sync::{Arc, MutexGuard, TryLockError};

use super::artist::{shared, ClipCtx, GcState, Lock, Shared, TSpec, TransCtx};
use super::axes::Child;
use super::lines::{simplify_params, Line2D};
use super::patches::{Patch, PatchKind};
use super::path::{new_path, Path, SimplifyParams, LINETO};
use super::renderer::Renderer;
use super::transforms::{Mat, Transform};
use crate::agg::pixfmt::Rgba;
use crate::agg::TransAffine;
use crate::backend::renderer_agg::{ArtistOp, ArtistOps, Gc, MarkerStamp, MarkersOp, PathOp, RendererAgg};

/// The artists of a slot: artist i of a batch of n has the points
/// `i * m .. (i + 1) * m` (`Lines`, `Patches`) or `offsets[i] .. offsets[i + 1]`
/// (`Ragged`) of the slot.
#[derive(Clone, Debug)]
pub enum SlotKind {
    Lines { style: Line2D, m: usize },
    Ragged { style: Line2D, offsets: Vec<usize> },
    /// Path patches with the path codes `codes`, created when `simplify`
    /// were the simplification settings.
    Patches { style: Patch, m: usize, codes: Vec<u8>, simplify: SimplifyParams, facecolors: Vec<Rgba> },
    /// The bars of `bar`: copies of the generic patch `style` (whose path is
    /// `path`, the unit rectangle) with the patch transform of the bounds
    /// (x0, y0), (x1, y1) of their two points (as `Patch.copy_many_rects`),
    /// the face `facecolors[i]` (if any) and the sticky edge `sticky[i]` on
    /// the axis `sticky_axis` (0: x, 1: y, None: no sticky edges).
    Rects { style: Patch, path: Arc<Path>, facecolors: Vec<Rgba>, sticky_axis: Option<usize>, sticky: Vec<f64> },
}

/// The patch transform of a bar with the bounds *b* (see `SlotKind::Rects`).
pub fn rect_matrix(b: &[[f64; 2]]) -> Mat {
    let ([x0, y0], [x1, y1]) = (b[0], b[1]);
    [[x1 - x0, 0.0, x0], [0.0, y1 - y0, y0], [0.0, 0.0, 1.0]]
}

/// `get_transform().get_affine()` of a bar with the bounds *b*, drawn with
/// the (affine) artist transform *at*: as `Patch::get_transform`, the patch
/// transform then *at*.
fn rect_affine(at: &Transform, b: &[[f64; 2]]) -> Mat {
    Transform::Affine(rect_matrix(b)).then(at).get_affine()
}

/// One artist per box of a batch: e.g. the lower whiskers.
#[derive(Clone, Debug)]
pub struct Slot {
    pub kind: SlotKind,
    pub xy: Vec<[f64; 2]>,
    /// lines without label are labelled `_child{index among the children}`
    pub auto_label: bool,
    /// the artists as children, once they are needed
    handles: Option<Vec<Child>>,
}

impl Slot {
    pub fn new(kind: SlotKind, xy: Vec<[f64; 2]>, auto_label: bool) -> Slot {
        Slot { kind, xy, auto_label, handles: None }
    }

    /// Per-box fill for a grouped plot. Install it before any handle is read.
    pub fn set_facecolors(&mut self, colors: Vec<Rgba>) -> bool {
        if let SlotKind::Patches { facecolors, .. } | SlotKind::Rects { facecolors, .. } = &mut self.kind {
            if self.handles.is_none() {
                *facecolors = colors;
                return true;
            }
        }
        false
    }

    /// Drop the sticky edges of the bars of the slot (before any handle
    /// is read).
    pub fn clear_sticky(&mut self) -> bool {
        if let SlotKind::Rects { sticky_axis, .. } = &mut self.kind {
            if self.handles.is_none() {
                *sticky_axis = None;
                return true;
            }
        }
        false
    }

    fn zorder(&self) -> f64 {
        match &self.kind {
            SlotKind::Lines { style, .. } | SlotKind::Ragged { style, .. } => style.base.zorder,
            SlotKind::Patches { style, .. } | SlotKind::Rects { style, .. } => style.base.zorder,
        }
    }

    fn points(&self, i: usize) -> &[[f64; 2]] {
        match &self.kind {
            SlotKind::Lines { m, .. } | SlotKind::Patches { m, .. } => &self.xy[i * m..(i + 1) * m],
            SlotKind::Ragged { offsets, .. } => &self.xy[offsets[i]..offsets[i + 1]],
            SlotKind::Rects { .. } => &self.xy[2 * i..2 * i + 2],
        }
    }

    /// The patch of artist *i* of a slot of patches or bars (*style* with
    /// the geometry and fill of that artist).
    fn patch_at(&self, i: usize, mut patch: Patch) -> Patch {
        match &self.kind {
            SlotKind::Patches { codes, simplify, facecolors, .. } => {
                if let Some(&face) = facecolors.get(i) {
                    patch.facecolor = face;
                }
                patch.kind = PatchKind::Generic {
                    path: Arc::new(new_path(self.points(i).to_vec(), Some(codes.clone()), *simplify)),
                    patch_transform: None,
                };
            }
            SlotKind::Rects { path, facecolors, .. } => {
                if let Some(&face) = facecolors.get(i) {
                    patch.facecolor = face;
                }
                patch.kind = PatchKind::Generic { path: path.clone(), patch_transform: Some(rect_matrix(self.points(i))) };
            }
            _ => unreachable!("not a slot of patches"),
        }
        patch
    }

    /// The most points an artist has.
    fn max_points(&self, n: usize) -> usize {
        match &self.kind {
            SlotKind::Lines { m, .. } | SlotKind::Patches { m, .. } => *m,
            SlotKind::Ragged { offsets, .. } => (0..n).map(|i| offsets[i + 1] - offsets[i]).max().unwrap_or(0),
            SlotKind::Rects { .. } => 2,
        }
    }
}

/// See the module documentation.  Artist *i* of slot *s* is child
/// `base + i * slots.len() + s` of the Axes.
#[derive(Debug)]
pub struct ArtistBatch {
    pub n: usize,
    pub base: usize,
    pub slots: Vec<Slot>,
    /// the Axes has the artists' handles instead of the batch
    pub exploded: bool,
}

impl ArtistBatch {
    pub fn len(&self) -> usize {
        self.n * self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The distinct zorders of the artists, in slot order.
    pub fn zorders(&self) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::new();
        for s in &self.slots {
            let z = s.zorder();
            if !out.iter().any(|v| v.to_bits() == z.to_bits()) {
                out.push(z);
            }
        }
        out
    }

    /// Give the lines of slot *s* the colours of *src* (its colour, gap
    /// colour and marker colours): the style the batch draws them with and
    /// the handles made from it.  False if the slot has no lines.
    pub fn set_line_colors(&mut self, s: usize, src: &Line2D) -> bool {
        const NAMES: [&str; 5] = ["color", "gapcolor", "markeredgecolor", "markerfacecolor", "markerfacecoloralt"];
        let slot = &mut self.slots[s];
        match &mut slot.kind {
            SlotKind::Lines { style, .. } | SlotKind::Ragged { style, .. } => {
                for name in NAMES {
                    style.copy_prop(src, name);
                }
            }
            _ => return false,
        }
        for child in slot.handles.iter().flatten() {
            if let Child::Line(line) = child {
                let mut line = line.lk();
                for name in NAMES {
                    line.copy_prop(src, name);
                }
            }
        }
        true
    }

    /// The artists of slot *s*, as the handles `Line2D.copy_many` and
    /// `Patch.copy_many_paths` make.
    pub fn handles(&mut self, s: usize) -> &[Child] {
        if self.slots[s].handles.is_none() {
            let nslots = self.slots.len();
            let (n, base) = (self.n, self.base);
            let slot = &self.slots[s];
            let handles = (0..n)
                .map(|i| {
                    let pts = slot.points(i);
                    match &slot.kind {
                        SlotKind::Lines { style, .. } | SlotKind::Ragged { style, .. } => {
                            let mut line = style.clone();
                            line.set_data(pts.iter().map(|p| p[0]).collect(), pts.iter().map(|p| p[1]).collect());
                            if slot.auto_label {
                                line.base.label = format!("_child{}", base + i * nslots + s);
                            }
                            Child::Line(shared(line))
                        }
                        SlotKind::Patches { style, .. } => Child::Patch(shared(slot.patch_at(i, style.clone()))),
                        SlotKind::Rects { style, sticky_axis, sticky, .. } => {
                            let mut patch = slot.patch_at(i, style.clone());
                            patch.sticky_x.clear();
                            patch.sticky_y.clear();
                            match sticky_axis {
                                Some(0) => patch.sticky_x.push(sticky[i]),
                                Some(_) => patch.sticky_y.push(sticky[i]),
                                None => {}
                            }
                            Child::Patch(shared(patch))
                        }
                    }
                })
                .collect();
            self.slots[s].handles = Some(handles);
        }
        self.slots[s].handles.as_deref().unwrap()
    }

    /// The handles of all artists in child order; the batch draws nothing
    /// from now on (its arrays are dropped).
    pub fn explode(&mut self) -> Vec<Child> {
        let nslots = self.slots.len();
        for s in 0..nslots {
            self.handles(s);
        }
        let mut out = Vec::with_capacity(self.len());
        for i in 0..self.n {
            for slot in &self.slots {
                out.push(slot.handles.as_ref().unwrap()[i].clone());
            }
        }
        if !self.exploded {
            self.exploded = true;
            for slot in &mut self.slots {
                slot.xy = Vec::new();
            }
        }
        out
    }

    /// The vertices that count for the data limits: (points, transform) of
    /// each slot of visible (if *visible_only*) lines.
    pub fn limit_points(&self, visible_only: bool) -> Vec<(&[[f64; 2]], &TSpec)> {
        self.slots
            .iter()
            .filter_map(|slot| match &slot.kind {
                SlotKind::Lines { style, .. } | SlotKind::Ragged { style, .. } if !visible_only || style.base.visible => {
                    Some((&slot.xy[..], &style.base.transform))
                }
                _ => None,
            })
            .collect()
    }

    /// The patches of the bars of the slots of bars (of visible bars if
    /// *visible_only*), for the data limits.
    pub fn rect_patches(&self, visible_only: bool) -> Vec<Patch> {
        let mut out = Vec::new();
        for slot in &self.slots {
            if let SlotKind::Rects { style, .. } = &slot.kind {
                if !visible_only || style.base.visible {
                    out.extend((0..self.n).map(|i| slot.patch_at(i, style.clone())));
                }
            }
        }
        out
    }

    /// The sticky edges (x, y) of the artists of the batch.
    pub fn sticky_edges(&self) -> (Vec<f64>, Vec<f64>) {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        if self.exploded {
            return (x, y);
        }
        for slot in &self.slots {
            if let SlotKind::Rects { sticky_axis: Some(axis), sticky, .. } = &slot.kind {
                if *axis == 0 { x.extend_from_slice(sticky) } else { y.extend_from_slice(sticky) }
            }
        }
        (x, y)
    }

    /// Each artist of the layer *z* drawing itself, in child order.
    fn draw_layer(
        &self,
        z: f64,
        renderer: &mut Renderer,
        tc: &TransCtx,
        clip: &ClipCtx,
        xbound: Option<(f64, f64)>,
        subslice_ok: bool,
    ) {
        // (with drawing disabled, for layouts, lines and patches do nothing)
        if self.exploded || renderer.disabled {
            return;
        }
        // one artist per slot, given the data of each box in turn
        enum Scratch<'a> {
            Line(Line2D, &'a Slot),
            Patch(&'a Patch, &'a Slot),
        }
        let mut scratch: Vec<Scratch> = self
            .slots
            .iter()
            .filter(|s| s.zorder().to_bits() == z.to_bits())
            .map(|s| match &s.kind {
                SlotKind::Lines { style, .. } | SlotKind::Ragged { style, .. } => Scratch::Line(style.clone(), s),
                SlotKind::Patches { style, .. } | SlotKind::Rects { style, .. } => Scratch::Patch(style, s),
            })
            .collect();
        for i in 0..self.n {
            for sc in &mut scratch {
                match sc {
                    Scratch::Line(line, slot) => {
                        let pts = slot.points(i);
                        line.set_data(pts.iter().map(|p| p[0]).collect(), pts.iter().map(|p| p[1]).collect());
                        line.base.clip_ident = next_clip_ident();
                        let ok = subslice_ok && line.base.transform == TSpec::Data;
                        line.draw(renderer, tc, clip, xbound, ok);
                    }
                    Scratch::Patch(style, slot) => {
                        let mut patch = slot.patch_at(i, (*style).clone());
                        patch.base.clip_ident = next_clip_ident();
                        patch.draw(renderer, tc, clip);
                    }
                }
            }
        }
    }
}

/// A clip identity (see `ArtistBase::clip_ident`) no artist has: artists
/// are identified by their (even) addresses.
fn next_clip_ident() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    NEXT.fetch_add(2, std::sync::atomic::Ordering::Relaxed)
}

/// An item of a run of `draw_run`: a child drawn at its zorder (for a
/// batch: its artists of that zorder).
pub type RunItem = (Child, f64);

/// Whether `draw_run` draws this child.
pub fn in_run(c: &Child) -> bool {
    matches!(c, Child::Line(_) | Child::Patch(_) | Child::Batch(_))
}

/// The number of artists of a run.
pub fn run_len(items: &[RunItem]) -> usize {
    items
        .iter()
        .map(|(c, z)| match c {
            Child::Batch(b) => {
                let b = b.lk();
                b.n * b.slots.iter().filter(|s| s.zorder().to_bits() == z.to_bits()).count()
            }
            _ => 1,
        })
        .sum()
}

/// Draw the items one after the other: `Line2D::draw`, `Patch::draw` and
/// the same for each artist of a batch.
pub fn draw_items(
    items: &[RunItem],
    renderer: &mut Renderer,
    tc: &TransCtx,
    clip: &ClipCtx,
    xbound: Option<(f64, f64)>,
    subslice_ok: bool,
) {
    for (c, z) in items {
        match c {
            Child::Line(l) => {
                let mut l = l.lk();
                let ok = subslice_ok && l.base.transform == TSpec::Data;
                l.draw(renderer, tc, clip, xbound, ok);
            }
            Child::Patch(p) => p.lk().draw(renderer, tc, clip),
            Child::Batch(b) => b.lk().draw_layer(*z, renderer, tc, clip, xbound, subslice_ok),
            _ => unreachable!("not an item of a run"),
        }
    }
}

/// Below this many artists a run is drawn artist by artist.
const MIN_RUN: usize = 256;

/// The most items planned (and locked) at a time: a longer run is drawn in
/// parts, so that the plans of very many artists do not all exist at once.
const MAX_PLANNED: usize = 16384;

/// Draw a run of items (see `in_run`), with the image of `draw_items`.
pub fn draw_run(
    items: &[RunItem],
    renderer: &mut Renderer,
    tc: &TransCtx,
    clip: &ClipCtx,
    xbound: Option<(f64, f64)>,
    subslice_ok: bool,
) {
    if renderer.foreign.is_some() || renderer.disabled || run_len(items) < MIN_RUN {
        return draw_items(items, renderer, tc, clip, xbound, subslice_ok);
    }
    // Consecutive layers of one batch may take the column-span path;
    // everything else is planned together as before, in the same order.
    let mut i = 0;
    while i < items.len() {
        if let Child::Batch(b) = &items[i].0 {
            let mut j = i + 1;
            while j < items.len() {
                match &items[j].0 {
                    Child::Batch(b2) if std::sync::Arc::ptr_eq(b, b2) => j += 1,
                    _ => break,
                }
            }
            if try_draw_batch_spans(&items[i..j], renderer, tc, clip, subslice_ok) {
                i = j;
                continue;
            }
        }
        let mut j = i + 1;
        while j < items.len() && !matches!(items[j].0, Child::Batch(_)) {
            j += 1;
        }
        draw_run_planned(&items[i..j], renderer, tc, clip, xbound, subslice_ok);
        i = j;
    }
}

/// `draw_run` by planning the artists and handing them to
/// `RendererAgg::draw_artists`.
fn draw_run_planned(
    items: &[RunItem],
    renderer: &mut Renderer,
    tc: &TransCtx,
    clip: &ClipCtx,
    xbound: Option<(f64, f64)>,
    subslice_ok: bool,
) {
    let mut start = 0;
    while start < items.len() {
        // as many items as have a plan, then the one that has none
        let mut locked = Locked::default();
        let mut planned: Vec<Planned> = Vec::new();
        let mut end = start;
        while end < items.len() && planned.len() < MAX_PLANNED {
            match locked.plan(&items[end], renderer, tc, clip, subslice_ok) {
                Some(p) => planned.push(p),
                None => break,
            }
            end += 1;
        }
        if !planned.is_empty() {
            draw_planned(&mut renderer.agg, &locked, &planned);
        }
        let full = planned.len() == MAX_PLANNED;
        drop(planned);
        drop(locked);
        // (the item that has no plan draws itself)
        if end < items.len() && !full {
            draw_items(&items[end..end + 1], renderer, tc, clip, xbound, subslice_ok);
            end += 1;
        }
        start = end;
    }
}

/// A box layer can be between unrelated items (including its own
/// medians). Flush the surrounding runs in order. Only split for a large
/// layer with the characteristic patch and two whiskers.
fn draw_planned(agg: &mut RendererAgg, locked: &Locked<'_>, planned: &[Planned]) {
    let mut start = 0;
    for (i, item) in planned.iter().enumerate() {
        let Planned::Layer { guard, slots } = item else { continue };
        let batch = &locked.batches[*guard].1;
        if batch.n < MIN_RUN
            || slots.len() != 3
            || !matches!(batch.slots[slots[0].slot].kind, SlotKind::Patches { m: 6, .. })
        {
            continue;
        }
        if i > start {
            agg.draw_artists(&Run::new(locked, &planned[start..i]));
        }
        // Failure leaves the layer untouched, so include it in the
        // ordinary run with the same path plans we already made.
        start = i + usize::from(draw_bxp_layer(agg, batch, slots).is_some());
    }
    if start < planned.len() {
        agg.draw_artists(&Run::new(locked, &planned[start..]));
    }
}

/// Recognize the actual draw operations, not just the plotting function.
/// This keeps custom transforms, styles, zorders and edited artists on
/// their usual path. Vector renderers never enter draw_planned.
fn draw_bxp_layer(agg: &mut RendererAgg, batch: &ArtistBatch, slots: &[SlotPlan]) -> Option<()> {
    use super::path::{CLOSEPOLY, MOVETO};
    use crate::agg::stroke::{LineCap, LineJoin};
    use crate::backend::bxp::VerticalBoxes;
    use crate::backend::path_converters::SnapMode;

    let [body, bottom, top] = slots else { return None };
    let patch = &batch.slots[body.slot];
    let SlotKind::Patches { codes, facecolors, .. } = &patch.kind else { return None };
    let shape = body.path.as_ref()?;
    let lower = bottom.path.as_ref()?;
    let upper = top.path.as_ref()?;
    let clip = shape.gc.cliprect?;
    let lw = shape.gc.linewidth;
    if codes.as_slice() != [MOVETO, LINETO, LINETO, LINETO, LINETO, CLOSEPOLY]
        || !facecolors.is_empty()
        || shape.gc.join != LineJoin::MiterRevert
        || shape.gc.cap != LineCap::Butt
        || lower.gc.color != upper.gc.color
        || lower.gc.cap != LineCap::Square
        || upper.gc.cap != LineCap::Square
        || slots.iter().any(|s| s.markers.is_some())
        || [shape, lower, upper].iter().any(|p| {
            p.trans != shape.trans
                || p.gc.cliprect != Some(clip)
                || p.gc.linewidth != lw
                || !p.gc.isaa
                || !p.gc.dashes.dashes.is_empty()
                || p.gc.snap_mode == SnapMode::False
        })
    {
        return None;
    }
    let face = shape.face?;
    let low = &batch.slots[bottom.slot];
    let high = &batch.slots[top.slot];
    if !matches!(low.kind, SlotKind::Lines { m: 2, .. }) || !matches!(high.kind, SlotKind::Lines { m: 2, .. }) {
        return None;
    }
    let half = 1. - patch.xy[0][0];
    let [mut lo, mut q1, mut q3, mut hi] = std::array::from_fn(|_| Vec::with_capacity(batch.n));
    for i in 0..batch.n {
        let x = (i + 1) as f64;
        let (l, r) = (x - half, x + half);
        let (b, t) = (low.points(i), high.points(i));
        let (a, z) = (b[0][1], t[0][1]);
        if [b[0][0], b[1][0], t[0][0], t[1][0]] != [x; 4]
            || patch.points(i) != [[l, a], [r, a], [r, z], [l, z], [l, a], [l, a]]
        {
            return None;
        }
        lo.push(b[1][1]);
        q1.push(a);
        q3.push(z);
        hi.push(t[1][1]);
    }
    agg.draw_vertical_bxp(&VerticalBoxes {
        lo: &lo,
        q1: &q1,
        q3: &q3,
        hi: &hi,
        colors: &vec![0; batch.n],
        palette: &[face],
        edge: Some(shape.gc.color),
        ink: lower.gc.color,
        width: 2. * half,
        linewidth: lw,
        clip,
        transform: shape.trans,
    })
    .then_some(())
}

/// The locks held while a run is drawn.
#[derive(Default)]
struct Locked<'a> {
    lines: Vec<MutexGuard<'a, Line2D>>,
    patches: Vec<MutexGuard<'a, Patch>>,
    /// (address of the batch, its lock)
    batches: Vec<(usize, MutexGuard<'a, ArtistBatch>)>,
    stamps: Stamps,
}

/// The marker stamps of a run.
#[derive(Default)]
struct Stamps {
    stamps: Vec<MarkerStamp>,
    /// (stamp, what it was made from) of the last line with markers
    last: Option<(usize, StampKey)>,
}

/// What a marker stamp depends on.
#[derive(PartialEq)]
struct StampKey {
    gc: (f64, Rgba, crate::agg::stroke::LineCap, crate::agg::stroke::LineJoin, crate::backend::path_converters::SnapMode),
    path: Path,
    trans: Mat,
    face: Option<Rgba>,
}

/// The `draw_path` call of an artist, except its path.
struct PathPlan {
    gc: Gc,
    face: Option<Rgba>,
    trans: TransAffine,
}

/// The `draw_markers` call of a line, except its points.
struct MarkersPlan {
    stamp: usize,
    cliprect: Option<[f64; 4]>,
    trans: TransAffine,
}

/// A slot of a batch layer.
struct SlotPlan {
    slot: usize,
    path: Option<PathPlan>,
    markers: Option<MarkersPlan>,
    simplify: SimplifyParams,
    /// whether the paths have only MOVETO and LINETO codes
    plain_codes: bool,
    /// bars: the transform of each bar (see `rect_affine`)
    affines: Vec<TransAffine>,
    /// bars of their own fills: the face of each bar's `draw_path` call
    faces: Vec<Option<Rgba>>,
}

/// How an item of a run is drawn (the indices are those of its lock in `Locked`).
enum Planned {
    Line { guard: usize, path: Option<PathPlan>, markers: Option<MarkersPlan> },
    Patch { guard: usize, path: Option<PathPlan> },
    Layer { guard: usize, slots: Vec<SlotPlan> },
}

fn try_lock<T>(m: &Shared<T>) -> Option<MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(g) => Some(g),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        // (locked for this run already: the artist is a child twice)
        Err(TryLockError::WouldBlock) => None,
    }
}

/// The `draw_path` call with the context *gc* and the face *face*, if
/// `RendererAgg::draw_artists` can make it.
fn path_plan(gc: &GcState, face: Option<Rgba>, affine: &Mat) -> Option<PathPlan> {
    let agg = gc.to_agg();
    RendererAgg::can_batch(&agg).then(|| PathPlan { face: gc.face(face, false), gc: agg, trans: TransAffine::from_matrix(affine) })
}

impl Stamps {
    /// The `draw_markers` call of *line* (see `Line2D::plan`), if
    /// `RendererAgg::draw_artists` can make it.
    fn markers_plan(&mut self, line: &Line2D, m: &super::lines::MarkerPlan, affine: &Mat, renderer: &Renderer) -> Option<MarkersPlan> {
        let agg = m.gc.to_agg();
        if !RendererAgg::can_batch(&agg) {
            return None;
        }
        let face = m.gc.face(Some(m.face), false);
        let gc = (agg.linewidth, agg.color, agg.cap, agg.join, agg.snap_mode);
        let stamp = match &self.last {
            Some((i, k)) if k.gc == gc && k.trans == m.trans && k.face == face && k.path == *line.marker_path() => *i,
            _ => {
                let stamp = renderer.agg.prepare_markers(&agg, line.marker_path(), &TransAffine::from_matrix(&m.trans), face);
                self.stamps.push(stamp);
                let key = StampKey { gc, path: line.marker_path().clone(), trans: m.trans, face };
                self.last = Some((self.stamps.len() - 1, key));
                self.stamps.len() - 1
            }
        };
        Some(MarkersPlan { stamp, cliprect: agg.cliprect, trans: TransAffine::from_matrix(affine) })
    }

    /// (path, markers) of *line* with the plan *plan*.
    fn line_plans(&mut self, line: &Line2D, plan: &super::lines::LinePlan, renderer: &Renderer) -> Option<(Option<PathPlan>, Option<MarkersPlan>)> {
        let path = match &plan.line {
            Some(gc) => Some(path_plan(gc, None, &plan.affine)?),
            None => None,
        };
        let markers = match &plan.markers {
            Some(m) => Some(self.markers_plan(line, m, &plan.affine, renderer)?),
            None => None,
        };
        Some((path, markers))
    }

    /// The plans of the slots of the layer *z* of *batch*.
    fn layer_plans(&mut self, batch: &ArtistBatch, z: f64, renderer: &Renderer, tc: &TransCtx, clip: &ClipCtx) -> Option<Vec<SlotPlan>> {
        if batch.exploded {
            return Some(Vec::new());
        }
        let params = simplify_params();
        let mut out = Vec::new();
        for (s, slot) in batch.slots.iter().enumerate() {
            if slot.zorder().to_bits() != z.to_bits() {
                continue;
            }
            match &slot.kind {
                SlotKind::Lines { style, .. } | SlotKind::Ragged { style, .. } => {
                    // (`Line2D::draw` uses all the points of lines it does
                    // not subslice: those of at most 1000 points)
                    if !style.has_default_drawstyle() || slot.max_points(batch.n) > 1000 {
                        return None;
                    }
                    let plan = style.plan(renderer, tc, clip)?;
                    let (path, markers) = self.line_plans(style, &plan, renderer)?;
                    out.push(SlotPlan { slot: s, path, markers, simplify: params, plain_codes: true, affines: Vec::new(), faces: Vec::new() });
                }
                SlotKind::Patches { style, codes, simplify, .. } => {
                    let plan = style.plan(tc, clip)?;
                    let path = match &plan.gc {
                        Some(gc) => Some(path_plan(gc, plan.face, &plan.affine)?),
                        None => None,
                    };
                    let plain_codes = codes.iter().all(|&c| c <= LINETO);
                    out.push(SlotPlan { slot: s, path, markers: None, simplify: *simplify, plain_codes, affines: Vec::new(), faces: Vec::new() });
                }
                SlotKind::Rects { style, facecolors, .. } => {
                    // (the gc and face of every bar; `Patch::plan` returns
                    // None for a non-affine transform)
                    let plan = style.plan(tc, clip)?;
                    let (path, affines, faces) = match &plan.gc {
                        Some(gc) => {
                            let path = path_plan(gc, plan.face, &plan.affine)?;
                            let at = tc.resolve(&style.base.transform);
                            let affines = (0..batch.n).map(|i| TransAffine::from_matrix(&rect_affine(&at, slot.points(i)))).collect();
                            // (as `Patch::plan` and `path_plan` for each bar)
                            let faces = facecolors.iter().map(|&f| if f.a != 0.0 { gc.face(Some(f), false) } else { None }).collect();
                            (Some(path), affines, faces)
                        }
                        None => (None, Vec::new(), Vec::new()),
                    };
                    out.push(SlotPlan { slot: s, path, markers: None, simplify: params, plain_codes: false, affines, faces });
                }
            }
        }
        Some(out)
    }
}

impl<'a> Locked<'a> {
    /// Lock *item* and plan its drawing; None if it draws itself (a line or
    /// patch is not locked then).
    fn plan(&mut self, item: &'a RunItem, renderer: &Renderer, tc: &TransCtx, clip: &ClipCtx, subslice_ok: bool) -> Option<Planned> {
        match &item.0 {
            Child::Line(l) => {
                let mut g = try_lock(l)?;
                let ok = subslice_ok && g.base.transform == TSpec::Data;
                if g.base.visible {
                    g.build_cache(ok);
                    g.cached_path()?;
                }
                let plan = g.plan(renderer, tc, clip)?;
                let (path, markers) = self.stamps.line_plans(&g, &plan, renderer)?;
                self.lines.push(g);
                Some(Planned::Line { guard: self.lines.len() - 1, path, markers })
            }
            Child::Patch(p) => {
                let g = try_lock(p)?;
                g.stored_path()?;
                let plan = g.plan(tc, clip)?;
                let path = match &plan.gc {
                    Some(gc) => Some(path_plan(gc, plan.face, &plan.affine)?),
                    None => None,
                };
                self.patches.push(g);
                Some(Planned::Patch { guard: self.patches.len() - 1, path })
            }
            Child::Batch(b) => {
                // (both layers of a batch may be in the run; a batch that has
                // no plan stays locked until the run so far is drawn)
                let key = Arc::as_ptr(b) as usize;
                let guard = match self.batches.iter().position(|(k, _)| *k == key) {
                    Some(i) => i,
                    None => {
                        self.batches.push((key, try_lock(b)?));
                        self.batches.len() - 1
                    }
                };
                let slots = self.stamps.layer_plans(&self.batches[guard].1, item.1, renderer, tc, clip)?;
                Some(Planned::Layer { guard, slots })
            }
            _ => None,
        }
    }
}

/// The artists of a planned run, for `RendererAgg::draw_artists`.
struct Run<'a> {
    locked: &'a Locked<'a>,
    planned: &'a [Planned],
    /// the index of the first artist of each planned item, and the total
    starts: Vec<usize>,
}

impl<'a> Run<'a> {
    fn new(locked: &'a Locked<'a>, planned: &'a [Planned]) -> Run<'a> {
        if locked.batches.is_empty() {
            return Run { locked, planned, starts: Vec::new() };
        }
        let mut starts = Vec::with_capacity(planned.len() + 1);
        let mut total = 0;
        for p in planned {
            starts.push(total);
            total += match p {
                Planned::Layer { guard, slots } => locked.batches[*guard].1.n * slots.len(),
                _ => 1,
            };
        }
        starts.push(total);
        Run { locked, planned, starts }
    }

    fn path_op<'b>(plan: &'b PathPlan, verts: &'b [[f64; 2]], codes: Option<&'b [u8]>, should_simplify: bool, threshold: f64) -> PathOp<'b> {
        PathOp {
            gc: &plan.gc,
            verts,
            codes,
            should_simplify,
            simplify_threshold: threshold,
            trans: &plan.trans,
            face: plan.face,
        }
    }

    fn markers_op<'b>(&'b self, plan: &'b MarkersPlan, points: &'b [[f64; 2]]) -> MarkersOp<'b> {
        MarkersOp { stamp: &self.locked.stamps.stamps[plan.stamp], cliprect: plan.cliprect, points, trans: &plan.trans }
    }
}

impl ArtistOps for Run<'_> {
    fn len(&self) -> usize {
        self.starts.last().copied().unwrap_or(self.planned.len())
    }

    fn get(&self, i: usize) -> ArtistOp<'_> {
        // Ordinary bars and lines each occupy one slot. Only a batch
        // layer can span multiple artists and require a binary search.
        let k = if self.starts.is_empty() { i } else { self.starts.partition_point(|&s| s <= i) - 1 };
        match &self.planned[k] {
            Planned::Line { guard, path, markers } => {
                let line = &self.locked.lines[*guard];
                // (an invisible line has no plans, and maybe no cache)
                let Some((p, xy)) = line.cached_path() else { return ArtistOp::default() };
                ArtistOp {
                    // (`Line2D::draw` draws no empty path, nor markers at no point)
                    path: path.as_ref().filter(|_| !p.vertices.is_empty()).map(|plan| {
                        Self::path_op(plan, &p.vertices, p.codes.as_deref(), p.should_simplify, p.simplify_threshold)
                    }),
                    markers: markers.as_ref().filter(|_| !xy.is_empty()).map(|plan| self.markers_op(plan, xy)),
                }
            }
            Planned::Patch { guard, path } => {
                let p = self.locked.patches[*guard].stored_path().unwrap();
                ArtistOp {
                    path: path.as_ref().map(|plan| {
                        Self::path_op(plan, &p.vertices, p.codes.as_deref(), p.should_simplify, p.simplify_threshold)
                    }),
                    markers: None,
                }
            }
            Planned::Layer { guard, slots } => {
                let batch = &self.locked.batches[*guard].1;
                let j = i - self.starts[k];
                let plan = &slots[j % slots.len()];
                let slot = &batch.slots[plan.slot];
                let row = j / slots.len();
                if let SlotKind::Rects { path: p, .. } = &slot.kind {
                    // (as `Planned::Patch`: the stored unit rectangle)
                    return ArtistOp {
                        path: plan.path.as_ref().map(|pp| {
                            let mut op = Self::path_op(pp, &p.vertices, p.codes.as_deref(), p.should_simplify, p.simplify_threshold);
                            op.trans = &plan.affines[row];
                            if let Some(&face) = plan.faces.get(row) {
                                op.face = face;
                            }
                            op
                        }),
                        markers: None,
                    };
                }
                let pts = slot.points(row);
                let (codes, fill) = match &slot.kind {
                    SlotKind::Patches { codes, facecolors, .. } => (Some(&codes[..]), facecolors.get(row)),
                    _ => (None, None),
                };
                // (`new_path`)
                let sp = plan.simplify;
                let should_simplify = sp.threshold > 0.0 && sp.simplify && pts.len() >= 128 && plan.plain_codes;
                ArtistOp {
                    path: plan
                        .path
                        .as_ref()
                        .filter(|_| codes.is_some() || !pts.is_empty())
                        .map(|p| {
                            let mut op = Self::path_op(p, pts, codes, should_simplify, sp.threshold);
                            if let Some(&face) = fill {
                                op.face = (face.a != 0.0).then_some(face);
                            }
                            op
                        }),
                    markers: plan.markers.as_ref().filter(|_| !pts.is_empty()).map(|m| self.markers_op(m, pts)),
                }
            }
        }
    }
}


/// A fast non-cryptographic hasher for the stamp cache keys (small integer
/// slices hashed hundreds of thousands of times per draw; the default
/// SipHash dominated emission).  Keys are compared in full, so collisions
/// only cost time.
#[derive(Default)]
struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_i32(&mut self, n: i32) {
        self.0 = (self.0.rotate_left(5) ^ n as u32 as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_i64(&mut self, n: i64) {
        self.0 = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.0 = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x517cc1b727220a95);
    }
}

type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;

/// Draw the layers *items* of one batch by column-span accumulation
/// (`RendererAgg::apply_column_spans`), if they qualify; false (drawing
/// nothing) when they do not, leaving the caller to draw them the usual
/// way.  This is the mass-boxplot path: the artists are tiny snapped
/// rectilinear segments and rectangles, tens of them overlapping in each
/// pixel column, so each distinct snapped geometry is recorded once as
/// column spans and every column's blend sequence is simulated once per
/// interval of constant sequence instead of blending every artist.
///
/// Qualification, per slot: an affine axis-aligned (or axis-swapped)
/// transform, antialiased solid-or-dashed strokes that snap (the snapper
/// quantizes the geometry to whole pixels, so a stamp recorded at a
/// canonical offset replays exactly at any whole-pixel offset), at most 32
/// points per artist, no curve codes, and markers of any kind.  Artists
/// crossing the clip rectangle are recorded individually (exact, including
/// the clipper); artists wholly outside it are culled.  Anything else --
/// non-finite or diagonal geometry under `SnapMode::Auto`, a ragged line
/// path -- abandons the fast path before anything is drawn.
/// The bounding box (x0, y0, x1, y1; exclusive) of column spans.
fn spans_bbox(spans: &[crate::backend::renderer_agg::ColumnSpan]) -> (i32, i32, i32, i32) {
    let mut b = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for s in spans {
        b.0 = b.0.min(s.col);
        b.1 = b.1.min(s.y0);
        b.2 = b.2.max(s.col + 1);
        b.3 = b.3.max(s.y1);
    }
    b
}

/// Everything a recorded snapped stamp depends on besides its relative
/// geometry: the graphics context fields `record_snapped_spans` reads,
/// the face, the dpi, the snap offset and the path codes.  (Hatch, clip
/// path and sketch are excluded by `can_batch` before this path.)
#[derive(Clone, PartialEq)]
struct StampStyle {
    linewidth: u64,
    color: [u64; 4],
    isaa: bool,
    cap: crate::agg::stroke::LineCap,
    join: crate::agg::stroke::LineJoin,
    dashes_offset: u64,
    dashes: Vec<(u64, u64)>,
    face: Option<[u64; 4]>,
    dpi: u64,
    snap_value: u64,
    codes: Option<Vec<u8>>,
}

impl StampStyle {
    fn of(gc: &crate::backend::renderer_agg::Gc, face: Option<Rgba>, dpi: f64, snap_value: f64, codes: Option<&[u8]>) -> StampStyle {
        StampStyle {
            linewidth: gc.linewidth.to_bits(),
            color: [gc.color.r.to_bits(), gc.color.g.to_bits(), gc.color.b.to_bits(), gc.color.a.to_bits()],
            isaa: gc.isaa,
            cap: gc.cap,
            join: gc.join,
            dashes_offset: gc.dashes.offset.to_bits(),
            dashes: gc.dashes.dashes.iter().map(|(a, b)| (a.to_bits(), b.to_bits())).collect(),
            face: face.map(|f| [f.r.to_bits(), f.g.to_bits(), f.b.to_bits(), f.a.to_bits()]),
            dpi: dpi.to_bits(),
            snap_value: snap_value.to_bits(),
            codes: codes.map(|c| c.to_vec()),
        }
    }

    fn hash_with(&self, geometry: &[i32]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = FastHasher::default();
        self.linewidth.hash(&mut h);
        self.color.hash(&mut h);
        self.isaa.hash(&mut h);
        (self.cap as u8).hash(&mut h);
        (self.join as u8).hash(&mut h);
        self.dashes_offset.hash(&mut h);
        self.dashes.hash(&mut h);
        self.face.hash(&mut h);
        self.dpi.hash(&mut h);
        self.snap_value.hash(&mut h);
        self.codes.hash(&mut h);
        geometry.hash(&mut h);
        h.finish()
    }
}

type StampTemplate = Arc<((i32, i32, i32, i32), Vec<crate::backend::renderer_agg::ColumnSpan>)>;

/// Recorded snapped stamps shared across draws and emission threads:
/// the distinct geometries of a mass boxplot are only a few hundred, and
/// re-recording them on every redraw (once per emission thread) was a
/// large part of the warm emission cost.  Keyed by a hash of style and
/// geometry, compared in full.
static STAMP_CACHE: std::sync::LazyLock<
    std::sync::Mutex<(std::collections::HashMap<u64, Vec<(StampStyle, Box<[i32]>, StampTemplate)>, FastBuildHasher>, usize)>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new((std::collections::HashMap::default(), 0)));

fn try_draw_batch_spans(
    items: &[RunItem],
    renderer: &mut Renderer,
    tc: &TransCtx,
    clip: &ClipCtx,
    subslice_ok: bool,
) -> bool {
    use crate::agg::basics::mpl_round_to_int;
    use crate::backend::path_converters::SnapMode;
    use crate::backend::renderer_agg::ColumnSpan;
    use std::collections::HashMap;

    let Child::Batch(batch) = &items[0].0 else { return false };
    let Some(batch) = try_lock(batch) else { return false };
    if batch.exploded || batch.n == 0 || renderer.agg.width == 0 || renderer.agg.height == 0 {
        return false;
    }
    let _ = subslice_ok; // (slot plans do not subslice: see layer_plans)
    let mut stamps = Stamps::default();
    let mut layers: Vec<Vec<SlotPlan>> = Vec::with_capacity(items.len());
    let mut total_artists = 0usize;
    for item in items {
        let Some(slots) = stamps.layer_plans(&batch, item.1, renderer, tc, clip) else { return false };
        total_artists += batch.n * slots.len();
        layers.push(slots);
    }
    if total_artists < MIN_RUN {
        return false;
    }
    // Per-slot emission state, prepared once.
    /// An axis-aligned affine map to Agg coordinates: x = a * u + b,
    /// y = c * v + d, where (u, v) is the point or its swap.  This is
    /// `TransAffine::transform` with the zero terms dropped (exact for
    /// finite points; non-finite points abandon the fast path either way).
    #[derive(Clone, Copy)]
    struct AxisMap {
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        swap: bool,
    }
    impl AxisMap {
        fn of(t: &TransAffine) -> Option<AxisMap> {
            if t.shx == 0.0 && t.shy == 0.0 {
                Some(AxisMap { a: t.sx, b: t.tx, c: t.sy, d: t.ty, swap: false })
            } else if t.sx == 0.0 && t.sy == 0.0 {
                Some(AxisMap { a: t.shx, b: t.tx, c: t.shy, d: t.ty, swap: true })
            } else {
                None
            }
        }
        #[inline]
        fn apply(&self, pt: [f64; 2]) -> (f64, f64) {
            let (u, v) = if self.swap { (pt[1], pt[0]) } else { (pt[0], pt[1]) };
            (u * self.a + self.b, v * self.c + self.d)
        }
    }
    struct PathEmit {
        map: AxisMap,
        snap_value: f64,
        margin: f64,
        clip: (i32, i32, i32, i32),
        style: StampStyle,
    }
    struct MarkersEmit {
        map: AxisMap,
        clip: (i32, i32, i32, i32),
        template: Vec<ColumnSpan>,
        template_bbox: (i32, i32, i32, i32),
    }
    struct SlotEmit {
        path: Option<PathEmit>,
        markers: Option<MarkersEmit>,
    }
    let dpi = renderer.agg.dpi;
    let mut emits: Vec<Vec<SlotEmit>> = Vec::with_capacity(layers.len());
    for slots in &layers {
        let mut layer = Vec::with_capacity(slots.len());
        for plan in slots {
            let slot = &batch.slots[plan.slot];
            let path = match &plan.path {
                Some(p) => {
                    let m = match &slot.kind {
                        SlotKind::Lines { m, .. } | SlotKind::Patches { m, .. } => *m,
                        SlotKind::Ragged { .. } | SlotKind::Rects { .. } => return false,
                    };
                    if m == 0 || m > 32 || !p.gc.isaa || p.gc.snap_mode == SnapMode::False {
                        return false;
                    }
                    if let SlotKind::Patches { codes, .. } = &slot.kind {
                        if !codes.iter().all(|&c| matches!(c, 1 | 2 | 79)) {
                            return false;
                        }
                    }
                    // The snapper's arithmetic (path_pipeline): the stroke
                    // width in pixels decides the half-pixel offset.
                    let snapping_lw = if p.gc.color.a == 0.0 { 0.0 } else { p.gc.linewidth * dpi / 72.0 };
                    let snap_value = if mpl_round_to_int(snapping_lw) % 2 != 0 { 0.5 } else { 0.0 };
                    let Some(map) = AxisMap::of(&renderer.agg.agg_trans(&p.trans)) else { return false };
                    let codes = match &slot.kind {
                        SlotKind::Patches { codes, .. } => Some(&codes[..]),
                        _ => None,
                    };
                    Some(PathEmit {
                        map,
                        snap_value,
                        margin: p.gc.linewidth * dpi / 72.0 + 2.0,
                        clip: renderer.agg.clip_buffer_rect(p.gc.cliprect),
                        style: StampStyle::of(&p.gc, p.face, dpi, snap_value, codes),
                    })
                }
                None => None,
            };
            let markers = match &plan.markers {
                Some(mk) => {
                    let Some(map) = AxisMap::of(&renderer.agg.marker_trans(&mk.trans)) else { return false };
                    let template = renderer.agg.marker_template_spans(&stamps.stamps[mk.stamp]);
                    Some(MarkersEmit {
                        map,
                        clip: renderer.agg.marker_clip_rect(mk.cliprect),
                        template_bbox: spans_bbox(&template),
                        template,
                    })
                }
                None => None,
            };
            layer.push(SlotEmit { path, markers });
        }
        emits.push(layer);
    }

    let width = renderer.agg.width as i32;
    let height = renderer.agg.height as i32;
    let threads = crate::backend::renderer_agg::collection_threads();

    // Emission is parallel over chunks of boxes within each layer (layers
    // in order, chunks merged in order, so spans stay in draw order).
    // Each thread keeps its own stamp caches.
    struct SlotCache {
        /// keyed by (face, geometry): a grouped plot's boxes share the
        /// slot but not the fill (`SlotKind::Patches::facecolors`)
        map: HashMap<(Option<[u64; 4]>, Box<[i32]>), u32, FastBuildHasher>,
        /// packed keys for the common shapes: a segment (dx, dy) and a
        /// rectangle (w, h), which most boxplot artists are
        packed: HashMap<(Option<[u64; 4]>, i64), u32, FastBuildHasher>,
        /// direct-mapped packed-key cache in front of `packed`
        direct: Vec<Option<((Option<[u64; 4]>, i64), u32)>>,
        /// (bounding box, spans) per distinct geometry
        templates: Vec<StampTemplate>,
    }

    impl Default for SlotCache {
        fn default() -> SlotCache {
            SlotCache { map: HashMap::default(), packed: HashMap::default(), direct: vec![None; 1024], templates: Vec::new() }
        }
    }
    let push_span = |out: &mut Vec<ColumnSpan>, s: ColumnSpan, clip: (i32, i32, i32, i32)| {
        if s.col >= clip.0 && s.col < clip.2 && s.col >= 0 && s.col < width {
            let y0 = s.y0.max(clip.1);
            let y1 = s.y1.min(clip.3);
            if y1 > y0 {
                out.push(ColumnSpan { y0, y1, ..s });
            }
        }
    };
    let agg = &renderer.agg;
    let batch_ref = &*batch;
    let mut columns: Vec<ColumnSpan> = Vec::with_capacity(total_artists * 4);
    for (slots, layer) in layers.iter().zip(&emits) {
        let nchunks = if total_artists < 8192 { 1 } else { (threads * 4).min(batch.n.max(1)) };
        let chunk_len = batch.n.div_ceil(nchunks.max(1));
        // The chunks that actually hold boxes: rounding chunk_len up
        // can leave trailing empty chunks (2049 boxes at 16 threads:
        // 64 chunks of 33 cover 2112, so the last chunk started past
        // the end and hi - lo underflowed into a capacity-overflow
        // panic).
        let nchunks = batch.n.div_ceil(chunk_len);
        let results: Vec<std::sync::Mutex<Option<Vec<ColumnSpan>>>> =
            (0..nchunks).map(|_| std::sync::Mutex::new(None)).collect();
        let aborted = std::sync::atomic::AtomicBool::new(false);
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        let work = |_: usize| {
            let mut caches: Vec<SlotCache> = (0..batch_ref.slots.len()).map(|_| SlotCache::default()).collect();
            loop {
                if aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let chunk = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if chunk >= nchunks {
                    return;
                }
                let (lo, hi) = (chunk * chunk_len, ((chunk + 1) * chunk_len).min(batch_ref.n));
                let mut out: Vec<ColumnSpan> = Vec::with_capacity((hi - lo) * slots.len() * 4);
                'boxes: for i in lo..hi {
                    for (plan, emit) in slots.iter().zip(layer) {
                        let slot = &batch_ref.slots[plan.slot];
                        let pts = slot.points(i);
                        if let (Some(p), Some(pe)) = (&plan.path, &emit.path) {
                            if !pts.is_empty() {
                                let codes = match &slot.kind {
                                    SlotKind::Patches { codes, .. } => Some(&codes[..]),
                                    _ => None,
                                };
                                // Per-box fill of a grouped plot, as in
                                // `ArtistOps::get`: it replaces the slot
                                // prototype's face for this row.
                                let face = match &slot.kind {
                                    SlotKind::Patches { facecolors, .. } => match facecolors.get(i) {
                                        Some(&f) => (f.a != 0.0).then_some(f),
                                        None => p.face,
                                    },
                                    _ => p.face,
                                };
                                let face_key = face.map(|f| [f.r.to_bits(), f.g.to_bits(), f.b.to_bits(), f.a.to_bits()]);
                                let mut snapped = [[0.0f64; 2]; 32];
                                let mut key = [0i32; 64];
                                let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
                                let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                                let mut prev: Option<(f64, f64)> = None;
                                for (k, pt) in pts.iter().enumerate() {
                                    let (x, y) = pe.map.apply(*pt);
                                    if !(x.is_finite() && y.is_finite()) {
                                        aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                                        break 'boxes;
                                    }
                                    if p.gc.snap_mode == SnapMode::Auto {
                                        if let Some((px, py)) = prev {
                                            if (px - x).abs() >= 1e-4 && (py - y).abs() >= 1e-4 {
                                                // the snapper would not snap
                                                aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                                                break 'boxes;
                                            }
                                        }
                                    }
                                    prev = Some((x, y));
                                    let sx = (x + 0.5).floor() + pe.snap_value;
                                    let sy = (y + 0.5).floor() + pe.snap_value;
                                    snapped[k] = [sx, sy];
                                    min_x = min_x.min(sx);
                                    max_x = max_x.max(sx);
                                    min_y = min_y.min(sy);
                                    max_y = max_y.max(sy);
                                }
                                let (cx0, cy0, cx1, cy1) = pe.clip;
                                let m = pe.margin;
                                if max_x + m <= cx0 as f64
                                    || min_x - m >= cx1 as f64
                                    || max_y + m <= cy0 as f64
                                    || min_y - m >= cy1 as f64
                                {
                                    // Wholly outside the clip rectangle: the
                                    // rasterizer would clip every cell away.
                                } else if min_x - m < cx0 as f64
                                    || max_x + m > cx1 as f64
                                    || min_y - m < cy0 as f64
                                    || max_y + m > cy1 as f64
                                {
                                    // Crossing the clip rectangle: record
                                    // this artist exactly as draw_artists
                                    // would.
                                    let op = ArtistOp {
                                        path: Some(PathOp {
                                            gc: &p.gc,
                                            verts: pts,
                                            codes,
                                            should_simplify: false,
                                            simplify_threshold: 0.0,
                                            trans: &p.trans,
                                            face,
                                        }),
                                        markers: None,
                                    };
                                    for s in agg.record_path_op_spans(&op) {
                                        push_span(&mut out, s, (0, 0, width, height));
                                    }
                                } else {
                                    let (ox, oy) = (snapped[0][0] - pe.snap_value, snapped[0][1] - pe.snap_value);
                                    for k in 0..pts.len() {
                                        key[2 * k] = (snapped[k][0] - snapped[0][0]) as i32;
                                        key[2 * k + 1] = (snapped[k][1] - snapped[0][1]) as i32;
                                    }
                                    let key = &key[..2 * pts.len()];
                                    // Packed key of a segment or of a
                                    // rectangle (0,0),(w,0),(w,h),(0,h),
                                    // (0,0),(0,0); None for other shapes.
                                    let packed = if pts.len() == 2 {
                                        Some(((key[2] as i64) << 32) | (key[3] as u32 as i64))
                                    } else if pts.len() == 6
                                        && key[3] == 0
                                        && key[4] == key[2]
                                        && key[6] == 0
                                        && key[7] == key[5]
                                        && key[8] == 0
                                        && key[9] == 0
                                        && key[10] == 0
                                        && key[11] == 0
                                    {
                                        Some(((key[2] as i64) << 32) | (key[5] as u32 as i64))
                                    } else {
                                        None
                                    };
                                    let cache = &mut caches[plan.slot];
                                    let direct_slot = packed.map(|pk| {
                                        let h = (pk as u64).wrapping_mul(0x517cc1b727220a95);
                                        ((h >> 32) as usize) & (cache.direct.len() - 1)
                                    });
                                    let cached = match (packed, direct_slot) {
                                        (Some(pk), Some(slot)) => match cache.direct[slot] {
                                            Some((k, idx)) if k == (face_key, pk) => Some(idx),
                                            _ => cache.packed.get(&(face_key, pk)).copied(),
                                        },
                                        _ => cache.map.get(&(face_key, key.into())).copied(),
                                    };
                                    let template = match cached {
                                        Some(idx) => idx,
                                        None => {
                                            // The stamp style of this row: the
                                            // slot style with this row's fill.
                                            let mut style = pe.style.clone();
                                            style.face = face_key;
                                            // Shared across draws/threads first.
                                            let hash = style.hash_with(key);
                                            let shared = {
                                                let guard = STAMP_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                                                guard.0.get(&hash).and_then(|bucket| {
                                                    bucket
                                                        .iter()
                                                        .find(|(s, geometry, _)| *s == style && &**geometry == key)
                                                        .map(|(_, _, t)| t.clone())
                                                })
                                            };
                                            let t = match shared {
                                                Some(t) => t,
                                                None => {
                                                    let verts: Vec<[f64; 2]> = (0..pts.len())
                                                        .map(|k| {
                                                            [key[2 * k] as f64 + pe.snap_value, key[2 * k + 1] as f64 + pe.snap_value]
                                                        })
                                                        .collect();
                                                    let spans = agg.record_snapped_spans(&p.gc, face, &verts, codes);
                                                    let t: StampTemplate = Arc::new((spans_bbox(&spans), spans));
                                                    let mut guard = STAMP_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                                                    if guard.1 > 16384 {
                                                        guard.0.clear();
                                                        guard.1 = 0;
                                                    }
                                                    guard.0.entry(hash).or_default().push((style, key.into(), t.clone()));
                                                    guard.1 += 1;
                                                    t
                                                }
                                            };
                                            let idx = cache.templates.len() as u32;
                                            cache.templates.push(t);
                                            match packed {
                                                Some(pk) => {
                                                    cache.packed.insert((face_key, pk), idx);
                                                }
                                                None => {
                                                    cache.map.insert((face_key, key.into()), idx);
                                                }
                                            }
                                            idx
                                        }
                                    };
                                    if let (Some(pk), Some(slot)) = (packed, direct_slot) {
                                        cache.direct[slot] = Some(((face_key, pk), template));
                                    }
                                    let (ox, oy) = (ox as i32, oy as i32);
                                    let (bbox, spans) = &*cache.templates[template as usize];
                                    if bbox.0 + ox >= pe.clip.0
                                        && bbox.1 + oy >= pe.clip.1
                                        && bbox.2 + ox <= pe.clip.2
                                        && bbox.3 + oy <= pe.clip.3
                                    {
                                        // Wholly inside the clip: no per-span
                                        // clipping (the common case).
                                        out.extend(spans.iter().map(|s| ColumnSpan {
                                            col: s.col + ox,
                                            y0: s.y0 + oy,
                                            y1: s.y1 + oy,
                                            ..*s
                                        }));
                                    } else {
                                        for s in spans {
                                            push_span(
                                                &mut out,
                                                ColumnSpan { col: s.col + ox, y0: s.y0 + oy, y1: s.y1 + oy, ..*s },
                                                pe.clip,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        if let (Some(mk), Some(me)) = (&plan.markers, &emit.markers) {
                            let stamp = &stamps.stamps[mk.stamp];
                            for pt in pts {
                                let (x, y) = me.map.apply(*pt);
                                if !(x.is_finite() && y.is_finite()) {
                                    aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                                    break 'boxes;
                                }
                                let (dx, dy) = (x.floor() as i32, y.floor() as i32);
                                if !agg.marker_hit(stamp, dx, dy) {
                                    continue;
                                }
                                let bbox = me.template_bbox;
                                if bbox.0 + dx >= me.clip.0
                                    && bbox.1 + dy >= me.clip.1
                                    && bbox.2 + dx <= me.clip.2
                                    && bbox.3 + dy <= me.clip.3
                                {
                                    out.extend(me.template.iter().map(|s| ColumnSpan {
                                        col: s.col + dx,
                                        y0: s.y0 + dy,
                                        y1: s.y1 + dy,
                                        ..*s
                                    }));
                                } else {
                                    for s in &me.template {
                                        push_span(
                                            &mut out,
                                            ColumnSpan { col: s.col + dx, y0: s.y0 + dy, y1: s.y1 + dy, ..*s },
                                            me.clip,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                *results[chunk].lock().unwrap() = Some(out);
            }
        };
        crate::pool::run(if nchunks == 1 { 1 } else { threads }, work);
        if aborted.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        for r in results {
            columns.append(&mut r.into_inner().unwrap().unwrap_or_default());
        }
    }
    renderer.agg.apply_column_spans(&columns, threads);
    true
}
