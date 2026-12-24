//! Shared artist machinery: transform specifications resolved at draw time,
//! graphics-context construction mirroring `GraphicsContextBase`, clipping.

use super::transforms::{Affine2D, Bbox, Mat, Transform, IDENTITY};
use crate::agg::pixfmt::Rgba;
use crate::agg::stroke::{LineCap, LineJoin};
use crate::backend::path_converters::SnapMode;
use crate::backend::renderer_agg::{ClipId, ClipPath, Dashes, Gc, MplPath};

/// Which of an axis' transforms (`get_xaxis_transform(which)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Grid,
    Tick1,
    Tick2,
}

/// An affine transform owned by the embedding layer (a Python transform),
/// evaluated when drawing.
pub trait ExtTransform: Send + Sync {
    /// The current 3x3 matrix (None if it cannot be evaluated).
    fn matrix(&self) -> Option<Mat>;
    /// Identity of the underlying object.
    fn ident(&self) -> usize;
    fn as_any(&self) -> &dyn std::any::Any;
}

#[derive(Clone)]
pub struct ExtT(pub std::sync::Arc<dyn ExtTransform>);

impl PartialEq for ExtT {
    fn eq(&self, other: &Self) -> bool {
        self.0.ident() == other.0.ident()
    }
}

impl std::fmt::Debug for ExtT {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExtT({:#x})", self.0.ident())
    }
}

/// Symbolic transform, resolved against a [`TransCtx`] when drawing.
#[derive(Clone, Debug, PartialEq)]
pub enum TSpec {
    Identity,
    Data,
    Axes,
    Figure,
    /// `fig.dpi_scale_trans`
    DpiScale,
    XAxis(Which),
    YAxis(Which),
    /// `get_xaxis_text1_transform(pad)` / text2 (pad in points)
    XText1(f64),
    XText2(f64),
    YText1(f64),
    YText2(f64),
    /// Title transform: transAxes + ScaledTranslation(0, pad/72, dpi_scale_trans)
    Title(f64),
    Affine(Mat),
    /// `ScaledTranslation(xt, yt, dpi_scale_trans)`
    ScaledTranslation(f64, f64),
    /// `a + b`
    Then(Box<TSpec>, Box<TSpec>),
    /// `blended_transform_factory(x, y)`
    Blend(Box<TSpec>, Box<TSpec>),
    /// An explicit transform.
    Fixed(Transform),
    /// `spine.get_spine_transform()` for spine 0..4 (left, right, bottom, top).
    Spine(usize),
    /// An affine transform evaluated by the embedding layer at draw time.
    Ext(ExtT),
}

impl TSpec {
    pub fn then(self, b: TSpec) -> TSpec {
        TSpec::Then(Box::new(self), Box::new(b))
    }
    pub fn blend(x: TSpec, y: TSpec) -> TSpec {
        TSpec::Blend(Box::new(x), Box::new(y))
    }
}

/// Spine placement (`Spine._position`).
#[derive(Clone, Debug, PartialEq)]
pub enum SpinePosition {
    Outward(f64),
    Axes(f64),
    Data(f64),
}

/// Everything needed to resolve a [`TSpec`].
#[derive(Clone, Debug)]
pub struct TransCtx {
    pub dpi: f64,
    pub trans_figure: Transform,
    pub dpi_scale: Transform,
    pub trans_axes: Option<Transform>,
    pub trans_data: Option<Transform>,
    /// spine positions: left, right, bottom, top
    pub spine_pos: [SpinePosition; 4],
    pub xtick_alignment: String,
    pub ytick_alignment: String,
}

impl TransCtx {
    pub fn figure_only(dpi: f64, trans_figure: Transform) -> TransCtx {
        TransCtx {
            dpi,
            trans_figure,
            dpi_scale: Transform::Affine(Affine2D::identity().scale(dpi, dpi).0),
            trans_axes: None,
            trans_data: None,
            spine_pos: [
                SpinePosition::Outward(0.0),
                SpinePosition::Outward(0.0),
                SpinePosition::Outward(0.0),
                SpinePosition::Outward(0.0),
            ],
            xtick_alignment: "center".into(),
            ytick_alignment: "center_baseline".into(),
        }
    }

    fn axes(&self) -> Transform {
        self.trans_axes.clone().unwrap_or_else(|| self.trans_figure.clone())
    }
    fn data(&self) -> Transform {
        self.trans_data.clone().unwrap_or_else(|| self.trans_figure.clone())
    }

    /// `Spine.get_spine_transform()` for spine index 0..4 (l, r, b, t).
    pub fn spine_transform(&self, idx: usize) -> Transform {
        let base = if idx < 2 {
            self.resolve(&TSpec::YAxis(Which::Grid))
        } else {
            self.resolve(&TSpec::XAxis(Which::Grid))
        };
        match &self.spine_pos[idx] {
            SpinePosition::Outward(amount) => {
                if *amount == 0.0 {
                    base
                } else {
                    let v = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)][idx];
                    let dx = amount * v.0 / 72.0;
                    let dy = amount * v.1 / 72.0;
                    base.then(&Transform::scaled_translation(dx, dy, &self.dpi_scale))
                }
            }
            SpinePosition::Axes(amount) => {
                let a = if idx < 2 {
                    Affine2D::from_values(0.0, 0.0, 0.0, 1.0, *amount, 0.0)
                } else {
                    Affine2D::from_values(1.0, 0.0, 0.0, 0.0, 0.0, *amount)
                };
                Transform::Affine(a.0).then(&base)
            }
            SpinePosition::Data(amount) => {
                let mut amount = *amount;
                if idx == 1 || idx == 3 {
                    amount -= 1.0;
                }
                if idx < 2 {
                    let x = Transform::Affine(Affine2D::identity().translate(amount, 0.0).0).then(&self.data());
                    Transform::blend(&x, &self.data())
                } else {
                    let y = Transform::Affine(Affine2D::identity().translate(0.0, amount).0).then(&self.data());
                    Transform::blend(&self.data(), &y)
                }
            }
        }
    }

    pub fn resolve(&self, spec: &TSpec) -> Transform {
        match spec {
            TSpec::Identity => Transform::Affine(IDENTITY),
            TSpec::Data => self.data(),
            TSpec::Axes => self.axes(),
            TSpec::Figure => self.trans_figure.clone(),
            TSpec::DpiScale => self.dpi_scale.clone(),
            TSpec::XAxis(w) => match w {
                Which::Grid => Transform::blend(&self.data(), &self.axes()),
                Which::Tick1 => self.spine_transform(2),
                Which::Tick2 => self.spine_transform(3),
            },
            TSpec::YAxis(w) => match w {
                Which::Grid => Transform::blend(&self.axes(), &self.data()),
                Which::Tick1 => self.spine_transform(0),
                Which::Tick2 => self.spine_transform(1),
            },
            TSpec::XText1(pad) => self
                .resolve(&TSpec::XAxis(Which::Tick1))
                .then(&Transform::scaled_translation(0.0, -1.0 * pad / 72.0, &self.dpi_scale)),
            TSpec::XText2(pad) => self
                .resolve(&TSpec::XAxis(Which::Tick2))
                .then(&Transform::scaled_translation(0.0, pad / 72.0, &self.dpi_scale)),
            TSpec::YText1(pad) => self
                .resolve(&TSpec::YAxis(Which::Tick1))
                .then(&Transform::scaled_translation(-1.0 * pad / 72.0, 0.0, &self.dpi_scale)),
            TSpec::YText2(pad) => self
                .resolve(&TSpec::YAxis(Which::Tick2))
                .then(&Transform::scaled_translation(pad / 72.0, 0.0, &self.dpi_scale)),
            TSpec::Title(pad) => self.axes().then(&Transform::scaled_translation(0.0, pad / 72.0, &self.dpi_scale)),
            TSpec::Affine(m) => Transform::Affine(*m),
            TSpec::ScaledTranslation(x, y) => Transform::scaled_translation(*x, *y, &self.dpi_scale),
            TSpec::Then(a, b) => self.resolve(a).then(&self.resolve(b)),
            TSpec::Blend(x, y) => Transform::blend(&self.resolve(x), &self.resolve(y)),
            TSpec::Fixed(t) => t.clone(),
            TSpec::Spine(i) => self.spine_transform(*i),
            TSpec::Ext(e) => Transform::Affine(e.0.matrix().unwrap_or(IDENTITY)),
        }
    }
}

/// Clip box specification of an artist.
#[derive(Clone, Debug, PartialEq)]
pub enum ClipBoxSpec {
    None,
    /// The box of the Axes, `TransformedBbox(unit, axes.patch transform)`
    /// while the patch is the unit square of the Axes (the clip box of
    /// `set_clip_path(axes.patch)` is a snapshot of the patch's rectangle,
    /// so a later `set_bounds` of the patch leaves it alone).
    AxesBbox,
    /// A bbox in display coordinates.
    Display(Bbox),
    /// `TransformedBbox(bbox, transform)`, evaluated when drawing (as for
    /// the clip box of a resized Axes patch, which follows layouts and
    /// the dpi of `savefig`).
    Transformed(Bbox, TSpec),
}

impl ClipBoxSpec {
    /// The clip box in display coordinates, as drawing reads it.
    pub fn resolve(&self, axes_bbox: Option<Bbox>, tc: &TransCtx) -> Option<Bbox> {
        match self {
            ClipBoxSpec::None => None,
            ClipBoxSpec::AxesBbox => axes_bbox,
            ClipBoxSpec::Display(b) => Some(*b),
            ClipBoxSpec::Transformed(b, t) => Some(b.transformed_bbox(&tc.resolve(t))),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClipPathSpec {
    pub path: std::sync::Arc<MplPath>,
    pub trans: TSpec,
    /// the embedding layer's clip path object, handed back to its renderers
    pub source: Option<ClipSource>,
    /// what renderers tell *path* from others by
    pub id: Option<ClipId>,
}

/// An opaque clip path object of the embedding layer (vector renderers
/// identify clip paths by object).
#[derive(Clone)]
pub struct ClipSource(pub std::sync::Arc<dyn std::any::Any + Send + Sync>);

impl std::fmt::Debug for ClipSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ClipSource({:p})", std::sync::Arc::as_ptr(&self.0))
    }
}

/// Common artist properties (`matplotlib.artist.Artist`).
#[derive(Clone, Debug)]
pub struct ArtistBase {
    pub visible: bool,
    pub alpha: Option<f64>,
    pub zorder: f64,
    pub clip_on: bool,
    pub clip_box: ClipBoxSpec,
    pub clip_path: Option<ClipPathSpec>,
    pub label: String,
    pub gid: Option<String>,
    pub url: Option<String>,
    pub snap: Option<bool>,
    pub sketch: Option<(f64, f64, f64)>,
    pub transform: TSpec,
    pub transform_set: bool,
    pub animated: bool,
    pub in_layout: bool,
    pub rasterized: bool,
    /// the identity graphics contexts give the clip box (`GcState::clip_owner`)
    /// instead of this artist's address, if not 0: for artists that only
    /// exist while they are drawn (see `batch`)
    pub clip_ident: usize,
    /// `get_path_effects()`, if not empty
    pub path_effects: Option<std::sync::Arc<dyn super::renderer::PathEffects>>,
}

static RC_PATH_EFFECTS: std::sync::RwLock<Option<std::sync::Arc<dyn super::renderer::PathEffects>>> =
    std::sync::RwLock::new(None);

/// Set `rcParams["path.effects"]` (None: no effects), which artists made
/// afterwards take.
pub fn set_rc_path_effects(e: Option<std::sync::Arc<dyn super::renderer::PathEffects>>) {
    *RC_PATH_EFFECTS.write().unwrap_or_else(|e| e.into_inner()) = e;
}

/// `rcParams["path.effects"]`.
pub fn rc_path_effects() -> Option<std::sync::Arc<dyn super::renderer::PathEffects>> {
    RC_PATH_EFFECTS.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// (rc version + 1, `rcParams["path.sketch"]`): 0 before the first read
static RC_SKETCH: std::sync::RwLock<(u64, Option<(f64, f64, f64)>)> = std::sync::RwLock::new((0, None));

/// `rcParams["path.sketch"]` (read again only after an rc change).
pub fn rc_sketch() -> Option<(f64, f64, f64)> {
    let version = super::rc::rc_version() + 1;
    {
        let c = RC_SKETCH.read().unwrap_or_else(|e| e.into_inner());
        if c.0 == version {
            return c.1;
        }
    }
    let v = match super::rc::rc().get("path.sketch") {
        Some(super::rc::RcValue::NumList(v)) if v.len() == 3 => Some((v[0], v[1], v[2])),
        _ => None,
    };
    *RC_SKETCH.write().unwrap_or_else(|e| e.into_inner()) = (version, v);
    v
}

impl Default for ArtistBase {
    /// The properties of a new artist: as `Artist.__init__`, its sketch
    /// parameters and path effects are those of the rcParams.
    fn default() -> Self {
        ArtistBase {
            visible: true,
            alpha: None,
            zorder: 0.0,
            clip_on: true,
            clip_box: ClipBoxSpec::None,
            clip_path: None,
            label: String::new(),
            gid: None,
            url: None,
            snap: None,
            sketch: rc_sketch(),
            transform: TSpec::Identity,
            transform_set: false,
            animated: false,
            in_layout: true,
            rasterized: false,
            clip_ident: 0,
            path_effects: rc_path_effects(),
        }
    }
}

/// Context needed to turn an artist's clip settings into a GC.
pub struct ClipCtx<'a> {
    pub axes_bbox: Option<Bbox>,
    pub trans: &'a TransCtx,
}

/// A graphics context under construction (`GraphicsContextBase`).
#[derive(Clone, Debug)]
pub struct GcState {
    pub alpha: f64,
    pub forced_alpha: bool,
    pub antialiased: bool,
    pub capstyle: LineCap,
    pub joinstyle: LineJoin,
    pub cliprect: Option<Bbox>,
    pub clippath: Option<ClipPath>,
    pub dashes: (f64, Option<Vec<f64>>),
    pub linewidth: f64,
    pub rgb: Rgba,
    /// whether `_rgb` was given as a 3-tuple (affects face alpha in Agg)
    pub snap: Option<bool>,
    pub sketch: Option<(f64, f64, f64)>,
    pub hatch: Option<(MplPath, Rgba, f64)>,
    /// the hatch pattern string of `hatch` (`gc.get_hatch()`)
    pub hatch_pattern: Option<String>,
    pub hatch_np: bool,
    /// identity of the artist whose clip box this is (renderers that compare
    /// clip boxes by identity see one object per artist)
    pub clip_owner: usize,
    /// `gc.get_url()` (vector backends make it a link)
    pub url: Option<String>,
    /// the source of `clippath`, if any
    pub clip_source: Option<ClipSource>,
}

impl Default for GcState {
    fn default() -> Self {
        GcState {
            alpha: 1.0,
            forced_alpha: false,
            antialiased: true,
            capstyle: LineCap::Butt,
            joinstyle: LineJoin::Round,
            cliprect: None,
            clippath: None,
            dashes: (0.0, None),
            linewidth: 1.0,
            rgb: Rgba::new(0.0, 0.0, 0.0, 1.0),
            snap: None,
            sketch: None,
            hatch: None,
            hatch_pattern: None,
            hatch_np: false,
            clip_owner: 0,
            url: None,
            clip_source: None,
        }
    }
}

impl GcState {
    /// `set_alpha`.
    pub fn set_alpha(&mut self, alpha: Option<f64>) {
        match alpha {
            Some(a) => {
                self.alpha = a;
                self.forced_alpha = true;
            }
            None => {
                self.alpha = 1.0;
                self.forced_alpha = false;
            }
        }
        let rgb = self.rgb;
        self.set_foreground(rgb);
    }

    /// `set_foreground(fg, isRGBA=True)`.
    pub fn set_foreground(&mut self, fg: Rgba) {
        if self.forced_alpha {
            self.rgb = Rgba::new(fg.r, fg.g, fg.b, self.alpha);
        } else {
            self.rgb = fg;
        }
    }

    pub fn set_dashes(&mut self, offset: f64, dashes: Option<Vec<f64>>) {
        self.dashes = (offset, dashes);
    }

    /// Apply `Artist._set_gc_clip`.
    pub fn set_clip_from(&mut self, base: &ArtistBase, ctx: &ClipCtx) {
        self.clip_owner = if base.clip_ident != 0 { base.clip_ident } else { base as *const ArtistBase as usize };
        if base.clip_on {
            if !matches!(base.clip_box, ClipBoxSpec::None) {
                self.cliprect = base.clip_box.resolve(ctx.axes_bbox, ctx.trans);
            }
            self.clippath = base.clip_path.as_ref().map(|cp| {
                let t = ctx.trans.resolve(&cp.trans);
                // TransformedPath: non-affine part applied to the path, the
                // affine part passed to the renderer.
                let (path, id) = if t.is_affine() {
                    (cp.path.clone(), cp.id.clone())
                } else {
                    (std::sync::Arc::new(super::path::transform_path_non_affine(&cp.path, &t)), None)
                };
                ClipPath { path, trans: crate::agg::TransAffine::from_matrix(&t.get_affine()), id }
            });
            self.clip_source = base.clip_path.as_ref().and_then(|cp| cp.source.clone());
        } else {
            self.cliprect = None;
            self.clippath = None;
            self.clip_source = None;
        }
    }

    /// Convert to the Agg backend's GC (`GCAgg` conversion).
    pub fn to_agg(&self) -> Gc {
        let dashes = match &self.dashes.1 {
            Some(seq) if !seq.is_empty() => Dashes::from_seq(self.dashes.0, seq),
            _ => Dashes::default(),
        };
        Gc {
            linewidth: self.linewidth,
            alpha: self.alpha,
            forced_alpha: self.forced_alpha,
            color: self.rgb,
            isaa: self.antialiased,
            cap: self.capstyle,
            join: self.joinstyle,
            cliprect: self.cliprect.map(|b| [b.x0, b.y0, b.x1, b.y1]),
            clippath: self.clippath.clone(),
            dashes,
            snap_mode: match self.snap {
                None => SnapMode::Auto,
                Some(true) => SnapMode::True,
                Some(false) => SnapMode::False,
            },
            hatch: self.hatch.as_ref().map(|(p, c, lw)| crate::backend::renderer_agg::Hatch {
                path: p.clone(),
                color: *c,
                linewidth: *lw,
            }),
            sketch: self.sketch,
        }
    }

    /// Face colour as `RendererAgg.draw_path` sees it (`face.a = gc.alpha`
    /// when alpha is forced or a 3-tuple was given).
    pub fn face(&self, face: Option<Rgba>, is_rgb_tuple: bool) -> Option<Rgba> {
        face.map(|mut f| {
            if self.forced_alpha || is_rgb_tuple {
                f.a = self.alpha;
            }
            f
        })
    }
}

/// `to_rgba(c, alpha)`: override alpha when given.
pub fn with_alpha(c: Rgba, alpha: Option<f64>) -> Rgba {
    match alpha {
        Some(a) => Rgba::new(c.r, c.g, c.b, a),
        None => c,
    }
}

pub fn parse_capstyle(s: &str) -> LineCap {
    match s {
        "round" => LineCap::Round,
        "projecting" => LineCap::Square,
        _ => LineCap::Butt,
    }
}

pub fn parse_joinstyle(s: &str) -> LineJoin {
    match s {
        "miter" => LineJoin::MiterRevert,
        "bevel" => LineJoin::Bevel,
        _ => LineJoin::Round,
    }
}

/// The name of the cap style *c* (`CapStyle`), as `parse_capstyle` takes it.
pub fn capstyle_name(c: LineCap) -> &'static str {
    match c {
        LineCap::Butt => "butt",
        LineCap::Square => "projecting",
        LineCap::Round => "round",
    }
}

/// The name of the join style *j* (`JoinStyle`), as `parse_joinstyle` takes it.
pub fn joinstyle_name(j: LineJoin) -> &'static str {
    match j {
        LineJoin::Miter | LineJoin::MiterRevert | LineJoin::MiterRound => "miter",
        LineJoin::Round => "round",
        LineJoin::Bevel => "bevel",
    }
}

/// Shared, mutable artist storage (artists are referenced from Python
/// handles as well as from their container).
pub type Shared<T> = std::sync::Arc<std::sync::Mutex<T>>;

pub fn shared<T>(t: T) -> Shared<T> {
    std::sync::Arc::new(std::sync::Mutex::new(t))
}

pub trait Lock<T> {
    fn lk(&self) -> std::sync::MutexGuard<'_, T>;
}

impl<T> Lock<T> for Shared<T> {
    fn lk(&self) -> std::sync::MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A count of the times the Rust model may have changed through the Python
/// API: locking a figure (when the lock is taken and when it is released),
/// setting properties through the handle of a line, text or patch, and
/// changing rcParams add to it.  While it is unchanged, what Python has read
/// from the model is still what the model holds (see `model_gen`).
static MODEL_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Count a change (or a possible change) of the model.
pub fn model_changed() {
    MODEL_GEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// The count of `model_changed`: views read before it last changed may be
/// out of date.
pub fn model_gen() -> u64 {
    MODEL_GEN.load(std::sync::atomic::Ordering::SeqCst)
}

/// The lock of a figure taken through the Python API, counting as a change
/// of the model when taken and when released (see `model_changed`).
pub struct ModelGuard<'a, T>(std::sync::MutexGuard<'a, T>);

impl<'a, T> ModelGuard<'a, T> {
    pub fn new(guard: std::sync::MutexGuard<'a, T>) -> Self {
        model_changed();
        ModelGuard(guard)
    }
}

impl<T> std::ops::Deref for ModelGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for ModelGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T> Drop for ModelGuard<'_, T> {
    fn drop(&mut self) {
        // (counted while the lock is still held: whatever read the count
        // before this reads the model again)
        model_changed();
    }
}

/// An artist implemented outside the Rust model (a Python artist drawn by
/// its own `draw` method through a renderer proxy).
pub trait ExtArtist: Send + Sync + std::fmt::Debug {
    fn zorder(&self) -> f64;
    fn visible(&self) -> bool;
    /// `get_animated()`
    fn animated(&self) -> bool {
        false
    }
    fn draw(&self, renderer: &mut super::renderer::Renderer);
    /// The kind of artists that are drawn in one group when they follow each
    /// other, visible or not; None for those drawn alone.  Images are of one
    /// kind if matplotlib's `_draw_list_compositing_images` would composite
    /// them (those that `can_composite()`, clipped, without a clip path).
    fn group_kind(&self) -> Option<std::num::NonZeroU8> {
        None
    }
    /// Draw *group*, artists that follow each other and are of one
    /// `group_kind()` (this one first): the same as one after the other, but
    /// for images, which are composited into one unless the figure or the
    /// renderer says not to (as Agg does).  *in_axes*: whether they are
    /// children of an Axes (else of a figure or a subfigure), which clips the
    /// image composited.
    fn draw_group(&self, group: &[std::sync::Arc<dyn ExtArtist>], renderer: &mut super::renderer::Renderer, in_axes: bool) {
        let _ = in_axes;
        for e in group {
            if e.visible() {
                e.draw(renderer);
            }
        }
    }
    /// Identity of the underlying object (for removal).
    fn ident(&self) -> usize;
    fn as_any(&self) -> &dyn std::any::Any;
    fn sticky_edges(&self) -> (Vec<f64>, Vec<f64>) {
        (Vec::new(), Vec::new())
    }
    /// `get_tightbbox(renderer)` for layout, if the artist takes part in it.
    fn tightbbox(&self, _renderer: &mut super::renderer::Renderer, _for_axes: bool) -> Option<super::transforms::Bbox> {
        None
    }
    /// For an axes drawn by the embedding layer, what `_update_title_position`
    /// takes from it for the titles of a related axes (see
    /// `Axes::title_extents`): the top and the y axis offset text box.
    fn title_extents(&self, _renderer: &mut super::renderer::Renderer) -> Option<(f64, Option<super::transforms::Bbox>)> {
        None
    }
}
