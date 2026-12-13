//! Port of `matplotlib.axis` (Tick, XTick/YTick, Axis, XAxis/YAxis).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::artist::{shared, ClipBoxSpec, ClipCtx, GcState, Lock, Shared, TSpec, TransCtx, Which};
use super::colors::ColorSpec;
use super::fonts::NumOrName;
use super::lines::Line2D;
use super::markers::MarkerStyle;
use super::rc::{rc, RcValue};
use super::renderer::{GlyphDraw, Renderer};
use super::scale::Scale;
use super::text::Text;
use super::ticker::{AxisInfo, Formatter, Locator, MaxNLocator, ScalarFormatter};
use super::transforms::{Bbox, Transform};
use crate::agg::TransAffine;
use crate::backend::renderer_agg::{CoverStamp, MarkerStamp};

pub const GRIDLINE_INTERPOLATION_STEPS: usize = 180;

/// Grid line properties passed through `grid(**kwargs)` / `tick_params(grid_*)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GridKw {
    pub color: Option<ColorSpec>,
    pub alpha: Option<Option<f64>>,
    pub linestyle: Option<String>,
    pub dashes: Option<(f64, Option<Vec<f64>>)>,
    pub linewidth: Option<f64>,
    pub zorder: Option<f64>,
    pub visible: Option<bool>,
    pub antialiased: Option<bool>,
}

/// `Axis._major_tick_kw` / `_minor_tick_kw`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TickKw {
    pub size: Option<f64>,
    pub width: Option<f64>,
    pub color: Option<ColorSpec>,
    pub tickdir: Option<String>,
    pub pad: Option<f64>,
    pub labelsize: Option<f64>,
    pub labelcolor: Option<ColorSpec>,
    pub labelfontfamily: Option<Vec<String>>,
    pub zorder: Option<f64>,
    pub grid_on: Option<bool>,
    pub tick1_on: Option<bool>,
    pub tick2_on: Option<bool>,
    pub label1_on: Option<bool>,
    pub label2_on: Option<bool>,
    pub labelrotation: Option<(String, f64)>,
    pub labelrotation_mode: Option<String>,
    pub grid: GridKw,
}

impl TickKw {
    pub fn update(&mut self, o: &TickKw) {
        macro_rules! up {
            ($($f:ident),*) => { $( if o.$f.is_some() { self.$f = o.$f.clone(); } )* };
        }
        up!(size, width, color, tickdir, pad, labelsize, labelcolor, labelfontfamily, zorder, grid_on, tick1_on, tick2_on, label1_on, label2_on, labelrotation, labelrotation_mode);
        macro_rules! upg {
            ($($f:ident),*) => { $( if o.grid.$f.is_some() { self.grid.$f = o.grid.$f.clone(); } )* };
        }
        upg!(color, alpha, linestyle, dashes, linewidth, zorder, visible, antialiased);
    }
}

fn rc_color_or(key: &str, fallback: &str) -> ColorSpec {
    let r = rc();
    match r.get(key) {
        Some(RcValue::Color(c)) => ColorSpec::Rgba(*c),
        Some(RcValue::Str(s)) if s == "inherit" => ColorSpec::Rgba(r.color(fallback)),
        Some(RcValue::Str(s)) if s == "none" => ColorSpec::None,
        _ => ColorSpec::Rgba(r.color(fallback)),
    }
}

#[derive(Clone, Debug)]
pub struct Tick {
    pub is_x: bool,
    pub major: bool,
    pub loc: f64,
    pub size: f64,
    pub width: f64,
    pub base_pad: f64,
    pub tickdir: String,
    pub labelrotation: (String, f64),
    pub zorder: f64,
    pub visible: bool,
    pub tick1line: Shared<Line2D>,
    pub tick2line: Shared<Line2D>,
    pub gridline: Shared<Line2D>,
    pub label1: Shared<Text>,
    pub label2: Shared<Text>,
}

fn tick_markers(is_x: bool, tickdir: &str) -> (&'static str, &'static str) {
    match (is_x, tickdir) {
        (true, "in") => ("tickup", "tickdown"),
        (true, "inout") => ("|", "|"),
        (true, _) => ("tickdown", "tickup"),
        (false, "in") => ("tickright", "tickleft"),
        (false, "inout") => ("_", "_"),
        (false, _) => ("tickleft", "tickright"),
    }
}

impl Tick {
    pub fn new(is_x: bool, loc: f64, major: bool, kw: &TickKw) -> Tick {
        let r = rc();
        let name = if is_x { "xtick" } else { "ytick" };
        let mm = if major { "major" } else { "minor" };
        let grid_on = kw.grid_on.unwrap_or_else(|| {
            let which = r.string("axes.grid.which");
            if major && (which == "both" || which == "major") {
                r.boolean("axes.grid")
            } else if !major && (which == "both" || which == "minor") {
                r.boolean("axes.grid")
            } else {
                false
            }
        });
        let size = kw.size.unwrap_or_else(|| r.num(&format!("{name}.{mm}.size")));
        let width = kw.width.unwrap_or_else(|| r.num(&format!("{name}.{mm}.width")));
        let base_pad = kw.pad.unwrap_or_else(|| r.num(&format!("{name}.{mm}.pad")));
        let color = kw.color.unwrap_or_else(|| ColorSpec::Rgba(r.color(&format!("{name}.color"))));
        let labelcolor = kw.labelcolor.unwrap_or_else(|| rc_color_or(&format!("{name}.labelcolor"), &format!("{name}.color")));
        let labelsize = kw.labelsize.unwrap_or_else(|| r.font_size(&format!("{name}.labelsize")));
        let labelrotation = kw.labelrotation.clone().unwrap_or(("default".into(), 0.0));
        let zorder = kw.zorder.unwrap_or(if major { 2.0 + 0.01 } else { 2.0 });
        // grid properties
        let grid_color = kw.grid.color.unwrap_or_else(|| match r.get(&format!("grid.{mm}.color")) {
            Some(RcValue::Color(c)) => ColorSpec::Rgba(*c),
            _ => ColorSpec::Rgba(r.color("grid.color")),
        });
        let grid_ls = kw.grid.linestyle.clone().unwrap_or_else(|| match r.get(&format!("grid.{mm}.linestyle")) {
            Some(RcValue::Str(s)) => s.clone(),
            _ => r.string("grid.linestyle"),
        });
        let grid_lw = kw.grid.linewidth.unwrap_or_else(|| match r.get(&format!("grid.{mm}.linewidth")) {
            Some(RcValue::Num(v)) => *v,
            _ => r.num("grid.linewidth"),
        });
        let mut grid_color_v = grid_color;
        let grid_alpha = match kw.grid.alpha {
            Some(a) => a,
            None => {
                // a colour with an explicit alpha channel provides the alpha
                match grid_color {
                    ColorSpec::Rgba(c) if c.a != 1.0 => {
                        grid_color_v = ColorSpec::rgba(c.r, c.g, c.b, 1.0);
                        Some(c.a)
                    }
                    _ => match r.get(&format!("grid.{mm}.alpha")) {
                        Some(RcValue::Num(v)) => Some(*v),
                        _ => Some(r.num("grid.alpha")),
                    },
                }
            }
        };

        let mk_tickline = |visible: bool| {
            let mut l = Line2D::new(Vec::new(), Vec::new());
            l.color = color;
            l.set_linestyle("none");
            l.base.zorder = zorder;
            l.base.visible = visible;
            l.markeredgecolor = color;
            l.markersize = size;
            l.markeredgewidth = width;
            l
        };
        let tick1 = mk_tickline(kw.tick1_on.unwrap_or(true));
        let tick2 = mk_tickline(kw.tick2_on.unwrap_or(true));
        let mut grid = Line2D::new(Vec::new(), Vec::new());
        grid.color = grid_color_v;
        grid.base.alpha = grid_alpha;
        grid.base.visible = grid_on;
        grid.set_linestyle(&grid_ls);
        grid.set_linewidth(grid_lw);
        grid.set_marker(MarkerStyle::named(""));
        if let Some((o, d)) = &kw.grid.dashes {
            grid.set_dashes(*o, d.clone());
        }
        if let Some(z) = kw.grid.zorder {
            grid.base.zorder = z;
        }
        if let Some(v) = kw.grid.visible {
            grid.base.visible = v;
        }
        if let Some(aa) = kw.grid.antialiased {
            grid.antialiased = aa;
        }
        grid.interpolation_steps = GRIDLINE_INTERPOLATION_STEPS;
        let mk_label = |visible: bool| {
            let mut t = Text::new(f64::NAN, f64::NAN, "");
            t.fontproperties = t.fontproperties.clone().with_size(labelsize);
            t.color = labelcolor.to_rgba(None);
            t.base.visible = visible;
            if let Some(f) = &kw.labelfontfamily {
                t.fontproperties.family = f.clone();
            }
            t.set_rotation_deg(labelrotation.1);
            if let Some(m) = &kw.labelrotation_mode {
                t.rotation_mode = m.clone();
            }
            t
        };
        let label1 = mk_label(kw.label1_on.unwrap_or(true));
        let label2 = mk_label(kw.label2_on.unwrap_or(false));
        let mut t = Tick {
            is_x,
            major,
            loc,
            size,
            width,
            base_pad,
            tickdir: String::new(),
            labelrotation,
            zorder,
            visible: true,
            tick1line: shared(tick1),
            tick2line: shared(tick2),
            gridline: shared(grid),
            label1: shared(label1),
            label2: shared(label2),
        };
        t.apply_tickdir(kw.tickdir.clone());
        // XTick / YTick specific initialisation
        let pad = t.pad();
        {
            let mut l1 = t.tick1line.lk();
            let mut l2 = t.tick2line.lk();
            let mut g = t.gridline.lk();
            let mut a = t.label1.lk();
            let mut b = t.label2.lk();
            if is_x {
                l1.set_data(vec![0.0], vec![0.0]);
                l1.base.transform = TSpec::XAxis(Which::Tick1);
                l2.set_data(vec![0.0], vec![1.0]);
                l2.base.transform = TSpec::XAxis(Which::Tick2);
                g.set_data(vec![0.0, 0.0], vec![0.0, 1.0]);
                g.base.transform = TSpec::XAxis(Which::Grid);
                a.x = 0.0;
                a.y = 0.0;
                a.va = "top".into();
                a.ha = r.string("xtick.alignment");
                a.base.transform = TSpec::XText1(pad);
                b.x = 0.0;
                b.y = 1.0;
                b.va = "bottom".into();
                b.ha = r.string("xtick.alignment");
                b.base.transform = TSpec::XText2(pad);
            } else {
                l1.set_data(vec![0.0], vec![0.0]);
                l1.base.transform = TSpec::YAxis(Which::Tick1);
                l2.set_data(vec![1.0], vec![0.0]);
                l2.base.transform = TSpec::YAxis(Which::Tick2);
                g.set_data(vec![0.0, 1.0], vec![0.0, 0.0]);
                g.base.transform = TSpec::YAxis(Which::Grid);
                a.x = 0.0;
                a.y = 0.0;
                a.va = r.string("ytick.alignment");
                a.ha = "right".into();
                a.base.transform = TSpec::YText1(pad);
                b.x = 1.0;
                b.y = 0.0;
                b.va = r.string("ytick.alignment");
                b.ha = "left".into();
                b.base.transform = TSpec::YText2(pad);
            }
            for l in [&mut *l1, &mut *l2, &mut *g] {
                l.base.transform_set = true;
            }
            a.base.transform_set = true;
            b.base.transform_set = true;
        }
        t.update_position(loc);
        t
    }

    pub fn tick_padding(&self) -> f64 {
        let p = match self.tickdir.as_str() {
            "in" => 0.0,
            "inout" => 0.5,
            _ => 1.0,
        };
        self.size * p
    }

    pub fn pad(&self) -> f64 {
        self.base_pad + self.tick_padding()
    }

    pub fn apply_tickdir(&mut self, tickdir: Option<String>) {
        let name = if self.is_x { "xtick" } else { "ytick" };
        let td = tickdir.unwrap_or_else(|| rc().string(&format!("{name}.direction")));
        self.tickdir = td;
        let (m1, m2) = tick_markers(self.is_x, &self.tickdir);
        let fs1 = self.tick1line.lk().marker.fillstyle;
        let fs2 = self.tick2line.lk().marker.fillstyle;
        self.tick1line.lk().set_marker(MarkerStyle::new(super::markers::MarkerSpec::Named(m1.into()), fs1));
        self.tick2line.lk().set_marker(MarkerStyle::new(super::markers::MarkerSpec::Named(m2.into()), fs2));
    }

    pub fn update_position(&mut self, loc: f64) {
        // Mutate the single data value in place (no allocation, and the
        // line cache survives when the location is unchanged, as it is on
        // a redraw with the same limits).
        fn set_one(line: &Shared<Line2D>, is_x: bool, loc: f64) {
            let mut l = line.lk();
            let data = if is_x { &mut l.xorig } else { &mut l.yorig };
            if data.len() == 1 {
                if data[0] != loc {
                    data[0] = loc;
                    l.invalidate();
                }
            } else if is_x {
                l.set_xdata(vec![loc]);
            } else {
                l.set_ydata(vec![loc]);
            }
        }
        set_one(&self.tick1line, self.is_x, loc);
        set_one(&self.tick2line, self.is_x, loc);
        set_one(&self.gridline, self.is_x, loc);
        if self.is_x {
            self.label1.lk().x = loc;
            self.label2.lk().x = loc;
        } else {
            self.label1.lk().y = loc;
            self.label2.lk().y = loc;
        }
        self.loc = loc;
    }

    /// `Tick._apply_params(**kw)` for the parameters in `kw`.
    pub fn apply_params(&mut self, kw: &TickKw) {
        if let Some(v) = kw.grid_on {
            self.gridline.lk().base.visible = v;
        }
        if let Some(v) = kw.tick1_on {
            self.tick1line.lk().base.visible = v;
        }
        if let Some(v) = kw.tick2_on {
            self.tick2line.lk().base.visible = v;
        }
        if let Some(v) = kw.label1_on {
            self.label1.lk().base.visible = v;
        }
        if let Some(v) = kw.label2_on {
            self.label2.lk().base.visible = v;
        }
        if kw.size.is_some() || kw.width.is_some() || kw.pad.is_some() || kw.tickdir.is_some() {
            if let Some(s) = kw.size {
                self.size = s;
            }
            if let Some(w) = kw.width {
                self.width = w;
            }
            if let Some(p) = kw.pad {
                self.base_pad = p;
            }
            let td = kw.tickdir.clone().unwrap_or_else(|| self.tickdir.clone());
            self.apply_tickdir(Some(td));
            for l in [&self.tick1line, &self.tick2line] {
                let mut l = l.lk();
                l.markersize = self.size;
                l.markeredgewidth = self.width;
            }
            let pad = self.pad();
            self.label1.lk().base.transform = if self.is_x { TSpec::XText1(pad) } else { TSpec::YText1(pad) };
            self.label2.lk().base.transform = if self.is_x { TSpec::XText2(pad) } else { TSpec::YText2(pad) };
        }
        if let Some(c) = kw.color {
            for l in [&self.tick1line, &self.tick2line] {
                let mut l = l.lk();
                l.color = c;
                l.markeredgecolor = c;
            }
        }
        if let Some(z) = kw.zorder {
            self.tick1line.lk().base.zorder = z;
            self.tick2line.lk().base.zorder = z;
            self.zorder = z;
        }
        if let Some(r) = &kw.labelrotation {
            self.labelrotation = r.clone();
            self.label1.lk().set_rotation_deg(r.1);
            self.label2.lk().set_rotation_deg(r.1);
        }
        for lab in [&self.label1, &self.label2] {
            let mut t = lab.lk();
            if let Some(s) = kw.labelsize {
                t.fontproperties.size = super::fonts::resolve_size(Some(s), None);
            }
            if let Some(c) = kw.labelcolor {
                t.color = c.to_rgba(None);
            }
            if let Some(f) = &kw.labelfontfamily {
                t.fontproperties.family = f.clone();
            }
            if let Some(m) = &kw.labelrotation_mode {
                t.rotation_mode = m.clone();
            }
        }
        let g = &kw.grid;
        let mut gl = self.gridline.lk();
        if let Some(c) = g.color {
            match (c, g.alpha) {
                (ColorSpec::Rgba(cc), None) if cc.a != 1.0 => {
                    gl.color = ColorSpec::rgba(cc.r, cc.g, cc.b, 1.0);
                    gl.base.alpha = Some(cc.a);
                }
                _ => gl.color = c,
            }
        }
        if let Some(a) = g.alpha {
            gl.base.alpha = a;
        }
        if let Some(ls) = &g.linestyle {
            gl.set_linestyle(ls);
        }
        if let Some((o, d)) = &g.dashes {
            gl.set_dashes(*o, d.clone());
        }
        if let Some(lw) = g.linewidth {
            gl.set_linewidth(lw);
        }
        if let Some(z) = g.zorder {
            gl.base.zorder = z;
        }
        if let Some(v) = g.visible {
            gl.base.visible = v;
        }
        if let Some(aa) = g.antialiased {
            gl.antialiased = aa;
        }
    }

    /// `_copy_tick_props(src, self)`.
    pub fn copy_props_from(&mut self, src: &Tick) {
        self.copy_props(&TickProps::of(src));
    }

    fn copy_props(&mut self, src: &TickProps) {
        text_update_from(&mut self.label1.lk(), &src.label1);
        text_update_from(&mut self.label2.lk(), &src.label2);
        self.tick1line.lk().update_from(&src.tick1line);
        self.tick2line.lk().update_from(&src.tick2line);
        self.gridline.lk().update_from(&src.gridline);
        self.visible = src.visible;
        self.loc = src.loc;
        self.size = src.size;
        self.width = src.width;
        self.base_pad = src.base_pad;
        self.labelrotation = src.labelrotation.clone();
        self.zorder = src.zorder;
        self.tickdir = src.tickdir.clone();
    }

}

/// The properties `Tick::copy_props_from` copies, cloned once so many
/// ticks can be created from them in parallel without locking the
/// source tick's artists each time.
struct TickProps {
    label1: Text,
    label2: Text,
    tick1line: Line2D,
    tick2line: Line2D,
    gridline: Line2D,
    visible: bool,
    loc: f64,
    size: f64,
    width: f64,
    base_pad: f64,
    labelrotation: (String, f64),
    zorder: f64,
    tickdir: String,
}

impl TickProps {
    fn of(src: &Tick) -> TickProps {
        TickProps {
            label1: src.label1.lk().clone(),
            label2: src.label2.lk().clone(),
            tick1line: src.tick1line.lk().clone(),
            tick2line: src.tick2line.lk().clone(),
            gridline: src.gridline.lk().clone(),
            visible: src.visible,
            loc: src.loc,
            size: src.size,
            width: src.width,
            base_pad: src.base_pad,
            labelrotation: src.labelrotation.clone(),
            zorder: src.zorder,
            tickdir: src.tickdir.clone(),
        }
    }
}

impl Tick {
    pub fn draw(&self, renderer: &mut Renderer, ctx: &TransCtx, clip: &ClipCtx, name: &str) {
        self.draw_labels(renderer, ctx, clip, name, None);
    }

    fn draw_labels(&self, renderer: &mut Renderer, ctx: &TransCtx, clip: &ClipCtx, name: &str,
                   mut extents: Option<&mut [Vec<Bbox>; 2]>) {
        renderer.artist_start();
        if self.visible {
            renderer.open_group(name, None);
            self.gridline.lk().draw(renderer, ctx, clip, None, false);
            self.tick1line.lk().draw(renderer, ctx, clip, None, false);
            self.tick2line.lk().draw(renderer, ctx, clip, None, false);
        }
        for (i, label) in [&self.label1, &self.label2].into_iter().enumerate() {
            let mut label = label.lk();
            let bb = if self.visible { label.draw_with_extent(renderer, ctx, clip) } else { None };
            if let Some(boxes) = &mut extents {
                if label.base.visible && label.base.in_layout {
                    boxes[i].push(bb.unwrap_or_else(|| label.get_window_extent(renderer, ctx)));
                }
            }
        }
        if self.visible {
            renderer.close_group(name);
        }
    }
}

/// `Text.update_from`.
pub fn text_update_from(dst: &mut Text, src: &Text) {
    dst.base.transform = src.base.transform.clone();
    dst.base.transform_set = src.base.transform_set;
    dst.base.visible = src.base.visible;
    dst.base.alpha = src.base.alpha;
    dst.base.clip_box = src.base.clip_box.clone();
    dst.base.clip_on = src.base.clip_on;
    dst.base.clip_path = src.base.clip_path.clone();
    dst.base.label = src.base.label.clone();
    dst.base.sketch = src.base.sketch;
    dst.color = src.color;
    dst.multialignment = src.multialignment.clone();
    dst.va = src.va.clone();
    dst.ha = src.ha.clone();
    dst.fontproperties = src.fontproperties.clone();
    dst.usetex = src.usetex;
    dst.rotation = src.rotation;
    dst.transform_rotates_text = src.transform_rotates_text;
    dst.linespacing = src.linespacing;
    dst.antialiased = src.antialiased;
}

/// Everything an Axis needs to know about its Axes while computing ticks.
pub struct AxisCtx<'a> {
    pub trans: &'a TransCtx,
    pub view: (f64, f64),
    pub data: (f64, f64),
    pub minpos: f64,
    pub axes_bbox: Bbox,
    pub dpi: f64,
}

/// Formatted tick labels cached across draws (mass-tick axes only; see
/// `Axis::format_labels`).  Keyed by the formatter descriptor, the exact
/// locations and the axis info the formatter saw, plus the offset string
/// it reported afterwards.
#[derive(Clone, Debug)]
struct FmtCache {
    descriptor: u64,
    locs: Vec<f64>,
    info_key: (u64, u64, u64, u64, u64, i64, u64),
    offset: String,
    labels: Vec<String>,
}

/// The context an `update_ticks` result was computed for, within one
/// draw/tightbbox epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UpdateKey {
    view: (u64, u64),
    data: (u64, u64),
    minpos: u64,
    dpi: u64,
    axes_bbox: (u64, u64, u64, u64),
    tick_space: i64,
}

#[derive(Clone, Debug)]
pub struct Axis {
    pub is_x: bool,
    pub visible: bool,
    pub zorder: f64,
    pub major_locator: Locator,
    pub minor_locator: Locator,
    pub major_formatter: Formatter,
    pub minor_formatter: Formatter,
    pub default_majloc: bool,
    pub default_minloc: bool,
    pub default_majfmt: bool,
    pub default_minfmt: bool,
    pub label: Shared<Text>,
    pub offset_text: Shared<Text>,
    pub labelpad: f64,
    pub major_ticks: Option<Vec<Tick>>,
    pub minor_ticks: Option<Vec<Tick>>,
    pub major_tick_kw: TickKw,
    pub minor_tick_kw: TickKw,
    pub autolabelpos: bool,
    pub label_position: String,
    pub tick_position: String,
    pub remove_overlapping_locs: bool,
    pub scale: Scale,
    pub autoscale_on: bool,
    pub is_default_label: bool,
    /// clip box of the tick gridlines (set via `set_clip_path(axes.patch)`)
    pub clip_box: ClipBoxSpec,
    /// cached formatted major/minor labels (see `FmtCache`)
    fmt_cache_major: Option<FmtCache>,
    fmt_cache_minor: Option<FmtCache>,
    /// within a draw/tightbbox epoch, the last `update_ticks` result:
    /// `Axis::draw` (and the spine-extent closure it calls) would otherwise
    /// re-run the locator and formatter two or three times per draw
    update_cache: Option<(UpdateKey, (Vec<usize>, Vec<usize>))>,
    update_epoch: bool,
    /// tick label layout/shaping templates by style fingerprint and text
    /// (shared with clones of the axis; templates are immutable)
    label_cache: Arc<Mutex<LabelCache>>,
}

pub const OFFSETTEXTPAD: f64 = 3.0;

impl Axis {
    pub fn new(is_x: bool) -> Axis {
        let r = rc();
        let mut label = Text::new(f64::NAN, f64::NAN, "");
        label.fontproperties = label.fontproperties.clone().with_size(r.font_size("axes.labelsize"));
        label.fontproperties.weight = super::fonts::parse_weight(&r.string("axes.labelweight"));
        label.color = r.color("axes.labelcolor");
        let offset_text = Text::new(f64::NAN, f64::NAN, "");
        let mut a = Axis {
            is_x,
            visible: true,
            zorder: 0.0,
            major_locator: Locator::MaxN(MaxNLocator::auto()),
            minor_locator: Locator::Null,
            major_formatter: Formatter::Scalar(ScalarFormatter::new()),
            minor_formatter: Formatter::Null,
            default_majloc: true,
            default_minloc: true,
            default_majfmt: true,
            default_minfmt: true,
            label: shared(label),
            offset_text: shared(offset_text),
            labelpad: r.num("axes.labelpad"),
            major_ticks: None,
            minor_ticks: None,
            major_tick_kw: TickKw::default(),
            minor_tick_kw: TickKw::default(),
            autolabelpos: true,
            label_position: if is_x { "bottom".into() } else { "left".into() },
            tick_position: if is_x { "bottom".into() } else { "left".into() },
            remove_overlapping_locs: true,
            scale: Scale::Linear,
            autoscale_on: true,
            is_default_label: true,
            clip_box: ClipBoxSpec::AxesBbox,
            fmt_cache_major: None,
            fmt_cache_minor: None,
            update_cache: None,
            update_epoch: false,
            label_cache: Arc::new(Mutex::new(LabelCache::default())),
        };
        a.init();
        a
    }

    pub fn name(&self) -> &'static str {
        if self.is_x {
            "x"
        } else {
            "y"
        }
    }

    /// `XAxis._init` / `YAxis._init`.
    pub fn init(&mut self) {
        let r = rc();
        let tick = if self.is_x { "xtick" } else { "ytick" };
        let tick_color = rc_color_or(&format!("{tick}.labelcolor"), &format!("{tick}.color"));
        {
            let mut l = self.label.lk();
            let mut o = self.offset_text.lk();
            if self.is_x {
                l.x = 0.5;
                l.y = 0.0;
                l.va = "top".into();
                l.ha = "center".into();
                l.base.transform = TSpec::blend(TSpec::Axes, TSpec::Identity);
                o.x = 1.0;
                o.y = 0.0;
                o.va = "top".into();
                o.ha = "right".into();
                o.base.transform = TSpec::blend(TSpec::Axes, TSpec::Identity);
            } else {
                l.x = 0.0;
                l.y = 0.5;
                l.va = "bottom".into();
                l.ha = "center".into();
                l.rotation = 90.0;
                l.rotation_mode = "anchor".into();
                l.base.transform = TSpec::blend(TSpec::Identity, TSpec::Axes);
                o.x = 0.0;
                o.y = 0.5;
                o.va = "baseline".into();
                o.ha = "left".into();
                o.base.transform = TSpec::blend(TSpec::Axes, TSpec::Identity);
            }
            l.base.transform_set = true;
            o.base.transform_set = true;
            o.fontproperties = o.fontproperties.clone().with_size(r.font_size(&format!("{tick}.labelsize")));
            o.color = tick_color.to_rgba(None);
        }
        self.label_position = if self.is_x { "bottom".into() } else { "left".into() };
    }

    /// `Axis.clear()`.
    pub fn clear(&mut self) {
        let r = rc();
        {
            let mut l = self.label.lk();
            l.reset_visual_defaults();
            l.color = r.color("axes.labelcolor");
            l.fontproperties = l.fontproperties.clone().with_size(r.font_size("axes.labelsize"));
            l.fontproperties.weight = super::fonts::parse_weight(&r.string("axes.labelweight"));
        }
        self.offset_text.lk().reset_visual_defaults();
        self.labelpad = r.num("axes.labelpad");
        self.init();
        self.set_scale(Scale::Linear);
        let which = r.string("axes.grid.which");
        self.major_tick_kw.grid_on = Some(r.boolean("axes.grid") && (which == "both" || which == "major"));
        self.minor_tick_kw.grid_on = Some(r.boolean("axes.grid") && (which == "both" || which == "minor"));
        self.reset_ticks();
    }

    pub fn reset_ticks(&mut self) {
        self.major_ticks = None;
        self.minor_ticks = None;
    }

    /// `_set_scale`.
    pub fn set_scale(&mut self, scale: Scale) {
        let (majloc, minloc, majfmt, minfmt) = scale.default_locators_and_formatters(self.is_x);
        self.scale = scale;
        self.major_locator = majloc;
        self.minor_locator = minloc;
        self.major_formatter = majfmt;
        self.minor_formatter = minfmt;
        self.default_majloc = true;
        self.default_minloc = true;
        self.default_majfmt = true;
        self.default_minfmt = true;
    }

    pub fn get_transform(&self) -> Option<super::transforms::ScaleTransform> {
        self.scale.transform()
    }

    fn scale_t(&self, v: f64) -> f64 {
        match self.scale.transform() {
            Some(t) => t.apply(v),
            None => v,
        }
    }

    fn get_tick(&self, major: bool) -> Tick {
        let kw = if major { &self.major_tick_kw } else { &self.minor_tick_kw };
        let t = Tick::new(self.is_x, 0.0, major, kw);
        t.gridline.lk().base.clip_box = self.clip_box.clone();
        t
    }

    pub fn major_ticks_mut(&mut self) -> &mut Vec<Tick> {
        if self.major_ticks.is_none() {
            let t = self.get_tick(true);
            self.major_ticks = Some(vec![t]);
        }
        self.major_ticks.as_mut().unwrap()
    }

    pub fn minor_ticks_mut(&mut self) -> &mut Vec<Tick> {
        if self.minor_ticks.is_none() {
            let t = self.get_tick(false);
            self.minor_ticks = Some(vec![t]);
        }
        self.minor_ticks.as_mut().unwrap()
    }

    /// `get_major_ticks(numticks)` growing the list.
    pub fn ensure_major_ticks(&mut self, n: usize) {
        self.ensure_ticks(true, n);
    }

    pub fn ensure_minor_ticks(&mut self, n: usize) {
        self.ensure_ticks(false, n);
    }

    fn ensure_ticks(&mut self, major: bool, n: usize) {
        let ticks = if major { self.major_ticks_mut() } else { self.minor_ticks_mut() };
        if ticks.len() >= n {
            return;
        }
        // Only the properties copied by _copy_tick_props are inherited from
        // tick zero. Resolve the remaining rc defaults once for this growth
        // (0.1.0 template), then clone the template in parallel chunks
        // (PR #17), appended in order. A normal Tick::clone shares the
        // five mutable artists, so each clone gets fresh shared artists.
        let mut template = self.get_tick(major);
        let ticks = if major { self.major_ticks_mut() } else { self.minor_ticks_mut() };
        template.copy_props_from(&ticks[0]);
        let missing = n - ticks.len();
        let threads = crate::pool::threads();
        let nchunks = if missing < 256 { 1 } else { (threads * 4).min(missing) };
        let chunk_len = missing.div_ceil(nchunks);
        let slots: Vec<Mutex<Vec<Tick>>> = (0..nchunks).map(|_| Mutex::new(Vec::new())).collect();
        crate::pool::for_each(threads, (0..nchunks).collect(), |c| {
            // saturating: rounding chunk_len up can leave trailing
            // chunks starting past `missing` (see batch.rs).
            let count = chunk_len.min(missing.saturating_sub(c * chunk_len));
            let mut made = Vec::with_capacity(count);
            for _ in 0..count {
                made.push(Tick {
                    tick1line: shared(template.tick1line.lk().clone()),
                    tick2line: shared(template.tick2line.lk().clone()),
                    gridline: shared(template.gridline.lk().clone()),
                    label1: shared(template.label1.lk().clone()),
                    label2: shared(template.label2.lk().clone()),
                    ..template.clone()
                });
            }
            *slots[c].lock().unwrap_or_else(|e| e.into_inner()) = made;
        });
        let ticks = if major { self.major_ticks.as_mut().unwrap() } else { self.minor_ticks.as_mut().unwrap() };
        ticks.reserve(missing);
        for slot in slots {
            ticks.extend(slot.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        // The template itself is the last tick, as in the sequential path;
        // the parallel clones above made `missing` ticks, so drop one.
        ticks.pop();
        ticks.push(template);
    }

    /// `set_tick_params(which, reset, **kw)`.
    pub fn set_tick_params(&mut self, which: &str, reset: bool, kw: &TickKw) {
        let r = rc();
        let gridwhich = r.string("axes.grid.which");
        if reset {
            if which == "major" || which == "both" {
                self.major_tick_kw = TickKw::default();
                self.major_tick_kw.grid_on = Some(r.boolean("axes.grid") && (gridwhich == "both" || gridwhich == "major"));
                self.major_tick_kw.update(kw);
            }
            if which == "minor" || which == "both" {
                self.minor_tick_kw = TickKw::default();
                self.minor_tick_kw.grid_on = Some(r.boolean("axes.grid") && (gridwhich == "both" || gridwhich == "minor"));
                self.minor_tick_kw.update(kw);
            }
            self.reset_ticks();
        } else {
            if which == "major" || which == "both" {
                self.major_tick_kw.update(kw);
                for t in self.major_ticks_mut().iter_mut() {
                    t.apply_params(kw);
                }
            }
            if which == "minor" || which == "both" {
                self.minor_tick_kw.update(kw);
                for t in self.minor_ticks_mut().iter_mut() {
                    t.apply_params(kw);
                }
            }
            if kw.label1_on.is_some() || kw.label2_on.is_some() {
                let v = self.major_tick_kw.label1_on.unwrap_or(false) || self.major_tick_kw.label2_on.unwrap_or(false);
                self.offset_text.lk().base.visible = v;
            }
            if let Some(c) = kw.labelcolor {
                self.offset_text.lk().color = c.to_rgba(None);
            }
        }
    }

    /// `grid(visible, which, **kwargs)`.
    pub fn grid(&mut self, visible: Option<bool>, which: &str, gkw: &GridKw) {
        let has_kw = *gkw != GridKw::default();
        let visible = if has_kw && visible.is_none() { Some(true) } else if has_kw { Some(true) } else { visible };
        let mut kw = TickKw { grid: gkw.clone(), ..TickKw::default() };
        if which == "minor" || which == "both" {
            kw.grid_on = Some(match visible {
                None => !self.minor_tick_kw.grid_on.unwrap_or(false),
                Some(v) => v,
            });
            self.set_tick_params("minor", false, &kw);
        }
        if which == "major" || which == "both" {
            kw.grid_on = Some(match visible {
                None => !self.major_tick_kw.grid_on.unwrap_or(false),
                Some(v) => v,
            });
            self.set_tick_params("major", false, &kw);
        }
    }

    pub fn tick_label_size(&self) -> f64 {
        let r = rc();
        let size = self.major_tick_kw.labelsize.unwrap_or_else(|| r.font_size(&format!("{}tick.labelsize", self.name())));
        super::fonts::resolve_size(Some(size), None)
    }

    /// `get_tick_space()`.
    pub fn tick_space(&self, ctx: &TransCtx) -> i64 {
        let ta = ctx.trans_axes.clone().unwrap_or_else(|| ctx.trans_figure.clone());
        let t = ta.then(&ctx.dpi_scale.inverted());
        let ends = Bbox::unit().transformed(&t);
        let (length, size) = if self.is_x {
            (ends.width() * 72.0, self.tick_label_size() * 3.0)
        } else {
            (ends.height() * 72.0, self.tick_label_size() * 2.0)
        };
        if size > 0.0 {
            (length / size).floor() as i64
        } else {
            i64::MAX
        }
    }

    pub fn axis_info(&self, ctx: &AxisCtx) -> AxisInfo {
        AxisInfo {
            view: ctx.view,
            data: ctx.data,
            minpos: ctx.minpos,
            tick_space: self.tick_space(ctx.trans),
            axis_name: if self.is_x { 'x' } else { 'y' },
            scale: self.scale.name().to_string(),
            major_locs: Vec::new(),
        }
    }

    pub fn get_majorticklocs(&self, ctx: &AxisCtx) -> Vec<f64> {
        let info = self.axis_info(ctx);
        self.major_locator.call(&info)
    }

    pub fn get_minorticklocs(&self, ctx: &AxisCtx) -> Vec<f64> {
        let mut info = self.axis_info(ctx);
        let major = self.major_locator.call(&info);
        info.major_locs = major.clone();
        let minor = self.minor_locator.call(&info);
        if !self.remove_overlapping_locs {
            return minor;
        }
        let tmaj: Vec<f64> = major.iter().map(|&v| self.scale_t(v)).collect();
        let (a, b) = (self.scale_t(ctx.view.0), self.scale_t(ctx.view.1));
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let tol = (hi - lo) * 1e-5;
        minor
            .into_iter()
            .filter(|&m| {
                let tm = self.scale_t(m);
                !tmaj.iter().any(|&t| (tm - t).abs() <= tol)
            })
            .collect()
    }

    fn tick_group_visible(kw: &TickKw) -> bool {
        kw.tick1_on != Some(false)
            || kw.tick2_on != Some(false)
            || kw.label1_on != Some(false)
            || kw.label2_on != Some(false)
            || kw.grid_on != Some(false)
    }

    /// Format *locs*, reusing the cached labels of a previous draw when
    /// the formatter, locations and axis info are unchanged (mass-tick
    /// axes only: below the threshold the formatter always runs, so
    /// ordinary charts keep matplotlib's call-every-draw semantics).
    /// The offset string is re-checked on a hit, and native formatters
    /// are primed so their derived offset/order state is current.
    /// Returns `true` when the labels are in *cache*.
    fn format_labels(
        fmt: &mut Formatter,
        cache: &mut Option<FmtCache>,
        locs: &[f64],
        info: &AxisInfo,
    ) -> Option<Vec<String>> {
        const CACHE_MIN_LOCS: usize = 256;
        if locs.len() < CACHE_MIN_LOCS {
            *cache = None;
            return Some(fmt.format_ticks(locs, info));
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        info.axis_name.hash(&mut h);
        info.scale.hash(&mut h);
        for v in &info.major_locs {
            v.to_bits().hash(&mut h);
        }
        let info_key = (
            info.view.0.to_bits(),
            info.view.1.to_bits(),
            info.data.0.to_bits(),
            info.data.1.to_bits(),
            info.minpos.to_bits(),
            info.tick_space,
            h.finish(),
        );
        let Some(descriptor) = fmt.descriptor_hash() else {
            // The formatter's state cannot be fingerprinted (external
            // formatter), so its labels must not be reused across draws.
            *cache = None;
            return Some(fmt.format_ticks(locs, info));
        };
        if let Some(c) = cache.as_ref() {
            if c.descriptor == descriptor && c.info_key == info_key && c.locs == locs {
                fmt.prime(locs, info);
                if fmt.get_offset() == c.offset {
                    return None;
                }
            }
        }
        let labels = fmt.format_ticks(locs, info);
        let offset = fmt.get_offset();
        *cache = Some(FmtCache { descriptor, locs: locs.to_vec(), info_key, offset, labels });
        None
    }

    fn apply_labels(ticks: &mut [Tick], locs: &[f64], labels: &[String]) {
        fn apply(ticks: &mut [Tick], locs: &[f64], labels: &[String]) {
            for (tick, (&loc, label)) in ticks.iter_mut().zip(locs.iter().zip(labels.iter())) {
                tick.update_position(loc);
                let mut l1 = tick.label1.lk();
                if l1.text != *label {
                    l1.text = label.clone();
                }
                drop(l1);
                let mut l2 = tick.label2.lk();
                if l2.text != *label {
                    l2.text = label.clone();
                }
            }
        }
        let n = locs.len();
        if n < 1024 {
            apply(&mut ticks[..n], locs, labels);
            return;
        }
        let threads = crate::pool::threads();
        let chunk = n.div_ceil(threads * 4);
        let pieces: Vec<(&mut [Tick], &[f64], &[String])> = ticks[..n]
            .chunks_mut(chunk)
            .zip(locs.chunks(chunk))
            .zip(labels.chunks(chunk))
            .map(|((t, l), s)| (t, l, s))
            .collect();
        crate::pool::for_each(threads, pieces, |(t, l, s)| apply(t, l, s));
    }

    /// Start an epoch in which repeated `update_ticks` calls with the
    /// same context reuse the first result (one draw of an axis asks
    /// two or three times).  Returns the saved state for `end_epoch`.
    fn begin_epoch(&mut self) -> (bool, Option<(UpdateKey, (Vec<usize>, Vec<usize>))>) {
        (std::mem::replace(&mut self.update_epoch, true), self.update_cache.take())
    }

    fn end_epoch(&mut self, saved: (bool, Option<(UpdateKey, (Vec<usize>, Vec<usize>))>)) {
        self.update_epoch = saved.0;
        self.update_cache = saved.1;
    }

    /// `_update_ticks()`: returns (major indices, minor indices) to draw.
    pub fn update_ticks(&mut self, ctx: &AxisCtx) -> (Vec<usize>, Vec<usize>) {
        let mut info = self.axis_info(ctx);
        let key = UpdateKey {
            view: (ctx.view.0.to_bits(), ctx.view.1.to_bits()),
            data: (ctx.data.0.to_bits(), ctx.data.1.to_bits()),
            minpos: ctx.minpos.to_bits(),
            dpi: ctx.dpi.to_bits(),
            axes_bbox: (ctx.axes_bbox.x0.to_bits(), ctx.axes_bbox.y0.to_bits(), ctx.axes_bbox.x1.to_bits(), ctx.axes_bbox.y1.to_bits()),
            tick_space: info.tick_space,
        };
        if self.update_epoch {
            if let Some((k, sel)) = &self.update_cache {
                if *k == key {
                    return sel.clone();
                }
            }
        }
        let mut nmaj = 0;
        let mut major_locs = Vec::new();
        if Self::tick_group_visible(&self.major_tick_kw) && !self.major_locator.is_null() {
            major_locs = self.major_locator.call(&info);
            self.ensure_major_ticks(major_locs.len());
            match Self::format_labels(&mut self.major_formatter, &mut self.fmt_cache_major, &major_locs, &info) {
                Some(labels) => Self::apply_labels(self.major_ticks.as_mut().unwrap(), &major_locs, &labels),
                None => {
                    let Axis { fmt_cache_major, major_ticks, .. } = self;
                    let labels = &fmt_cache_major.as_ref().unwrap().labels;
                    Self::apply_labels(major_ticks.as_mut().unwrap(), &major_locs, labels);
                }
            }
            nmaj = major_locs.len();
        }
        let mut nmin = 0;
        if Self::tick_group_visible(&self.minor_tick_kw) && !self.minor_locator.is_null() {
            if major_locs.is_empty() && !self.major_locator.is_null() {
                major_locs = self.major_locator.call(&info);
            }
            info.major_locs = major_locs.clone();
            let mut minor_locs = self.minor_locator.call(&info);
            if self.remove_overlapping_locs {
                let tmaj: Vec<f64> = major_locs.iter().map(|&v| self.scale_t(v)).collect();
                let (a, b) = (self.scale_t(ctx.view.0), self.scale_t(ctx.view.1));
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let tol = (hi - lo) * 1e-5;
                minor_locs.retain(|&m| {
                    let tm = self.scale_t(m);
                    !tmaj.iter().any(|&t| (tm - t).abs() <= tol)
                });
            }
            self.ensure_minor_ticks(minor_locs.len());
            match Self::format_labels(&mut self.minor_formatter, &mut self.fmt_cache_minor, &minor_locs, &info) {
                Some(labels) => Self::apply_labels(self.minor_ticks.as_mut().unwrap(), &minor_locs, &labels),
                None => {
                    let Axis { fmt_cache_minor, minor_ticks, .. } = self;
                    let labels = &fmt_cache_minor.as_ref().unwrap().labels;
                    Self::apply_labels(minor_ticks.as_mut().unwrap(), &minor_locs, labels);
                }
            }
            nmin = minor_locs.len();
        }
        let result = if nmaj + nmin == 0 {
            (Vec::new(), Vec::new())
        } else {
            let (mut lo, mut hi) = ctx.view;
            if lo > hi {
                std::mem::swap(&mut lo, &mut hi);
            }
            let (ia, ib) = (self.scale_t(lo), self.scale_t(hi));
            let contains = |v: f64| {
                let (a, b) = if ia > ib { (ib, ia) } else { (ia, ib) };
                let rtol = (b - a) * 1e-10;
                a - rtol <= v && v <= b + rtol
            };
            let mj: Vec<usize> = (0..nmaj)
                .filter(|&i| contains(self.scale_t(self.major_ticks.as_ref().unwrap()[i].loc)))
                .collect();
            let mn: Vec<usize> = (0..nmin)
                .filter(|&i| contains(self.scale_t(self.minor_ticks.as_ref().unwrap()[i].loc)))
                .collect();
            (mj, mn)
        };
        if self.update_epoch {
            self.update_cache = Some((key, result.clone()));
        }
        result
    }

    fn ticks_iter<'a>(&'a self, sel: &'a (Vec<usize>, Vec<usize>)) -> impl Iterator<Item = &'a Tick> + 'a {
        let maj = self.major_ticks.as_deref().unwrap_or(&[]);
        let min = self.minor_ticks.as_deref().unwrap_or(&[]);
        sel.0.iter().map(move |&i| &maj[i]).chain(sel.1.iter().map(move |&i| &min[i]))
    }

    /// `_get_ticklabel_bboxes`.
    pub fn ticklabel_bboxes(&self, sel: &(Vec<usize>, Vec<usize>), renderer: &mut Renderer, ctx: &TransCtx) -> (Vec<Bbox>, Vec<Bbox>) {
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        for t in self.ticks_iter(sel) {
            let l1 = t.label1.lk();
            if l1.base.visible && l1.base.in_layout {
                b1.push(l1.get_window_extent(renderer, ctx));
            }
        }
        for t in self.ticks_iter(sel) {
            let l2 = t.label2.lk();
            if l2.base.visible && l2.base.in_layout {
                b2.push(l2.get_window_extent(renderer, ctx));
            }
        }
        (b1, b2)
    }

    /// `Spine.get_window_extent` padding for this axis' drawn ticks.
    pub fn spine_window_extent(&mut self, spine_idx: usize, bb: Bbox, ctx: &AxisCtx) -> Bbox {
        if !self.visible {
            return bb;
        }
        let sel = self.update_ticks(ctx);
        let mut bboxes = vec![bb];
        let maj = self.major_ticks.as_deref().unwrap_or(&[]);
        let min = self.minor_ticks.as_deref().unwrap_or(&[]);
        let picks: Vec<&Tick> = sel.0.first().map(|&i| &maj[i]).into_iter().chain(sel.1.first().map(|&i| &min[i])).collect();
        for tick in picks {
            let mut bb0 = bb;
            let tickl = tick.size;
            let (po, pi) = match tick.tickdir.as_str() {
                "out" => (1.0, 0.0),
                "in" => (0.0, 1.0),
                _ => (0.5, 0.5),
            };
            let padout = po * tickl / 72.0 * ctx.dpi;
            let padin = pi * tickl / 72.0 * ctx.dpi;
            if tick.tick1line.lk().base.visible {
                if spine_idx == 0 {
                    bb0.x0 -= padout;
                    bb0.x1 += padin;
                } else if spine_idx == 2 {
                    bb0.y0 -= padout;
                    bb0.y1 += padin;
                }
            }
            if tick.tick2line.lk().base.visible {
                if spine_idx == 1 {
                    bb0.x1 += padout;
                    bb0.x0 -= padin;
                } else if spine_idx == 3 {
                    bb0.y1 += padout;
                    bb0.y0 -= padout;
                }
            }
            bboxes.push(bb0);
        }
        Bbox::union(&bboxes)
    }

    /// `_update_label_position`; `spine_bb` is the window extent of the
    /// spine on the label side.
    pub fn update_label_position(&mut self, bboxes: &[Bbox], bboxes2: &[Bbox], spine_bb: Bbox, dpi: f64) {
        if !self.autolabelpos {
            return;
        }
        let mut l = self.label.lk();
        if self.is_x {
            if self.label_position == "bottom" {
                let mut all = bboxes.to_vec();
                all.push(spine_bb);
                let bbox = Bbox::union(&all);
                l.y = bbox.y0 - self.labelpad * dpi / 72.0;
            } else {
                let mut all = bboxes2.to_vec();
                all.push(spine_bb);
                let bbox = Bbox::union(&all);
                l.y = bbox.y1 + self.labelpad * dpi / 72.0;
            }
        } else if self.label_position == "left" {
            let mut all = bboxes.to_vec();
            all.push(spine_bb);
            let bbox = Bbox::union(&all);
            l.x = bbox.x0 - self.labelpad * dpi / 72.0;
        } else {
            let mut all = bboxes2.to_vec();
            all.push(spine_bb);
            let bbox = Bbox::union(&all);
            l.x = bbox.x1 + self.labelpad * dpi / 72.0;
        }
    }

    /// `_update_offset_text_position`.
    pub fn update_offset_text_position(&mut self, bboxes: &[Bbox], bboxes2: &[Bbox], axes_bbox: Bbox, dpi: f64) {
        let mut o = self.offset_text.lk();
        if self.is_x {
            if self.tick_position == "bottom" {
                let bottom = if bboxes.is_empty() { axes_bbox.ymin() } else { Bbox::union(bboxes).y0 };
                o.y = bottom - OFFSETTEXTPAD * dpi / 72.0;
            } else {
                let top = if bboxes2.is_empty() { axes_bbox.ymax() } else { Bbox::union(bboxes2).y1 };
                o.y = top + OFFSETTEXTPAD * dpi / 72.0;
            }
        } else {
            let top = axes_bbox.ymax();
            o.y = top + OFFSETTEXTPAD * dpi / 72.0;
        }
    }

    /// `get_ticks_position()` helper: 1 ("bottom"/"left"), 2, "default" or "unknown".
    pub fn ticks_position(&mut self) -> &'static str {
        let mut reps: Vec<(bool, bool, bool, bool)> = Vec::new();
        if !self.major_locator.is_null() {
            let t = &self.major_ticks_mut()[0];
            reps.push((t.tick1line.lk().base.visible, t.tick2line.lk().base.visible, t.label1.lk().base.visible, t.label2.lk().base.visible));
        }
        if !self.minor_locator.is_null() {
            let t = &self.minor_ticks_mut()[0];
            reps.push((t.tick1line.lk().base.visible, t.tick2line.lk().base.visible, t.label1.lk().base.visible, t.label2.lk().base.visible));
        }
        let (one, two) = if self.is_x { ("bottom", "top") } else { ("left", "right") };
        if reps.iter().all(|r| r.0 && !r.1 && r.2 && !r.3) {
            one
        } else if reps.iter().all(|r| r.1 && !r.0 && r.3 && !r.2) {
            two
        } else if reps.iter().all(|r| r.0 && r.1 && r.2 && !r.3) {
            "default"
        } else {
            "unknown"
        }
    }

    // No formatter or renderer callbacks to change the labels during a draw.
    fn fixed_labels(&self, renderer: &Renderer) -> bool {
        matches!(self.major_locator, Locator::Fixed { .. })
            && matches!(self.major_formatter, Formatter::Fixed { .. })
            && matches!(self.minor_locator, Locator::Null)
            && matches!(self.scale, Scale::Linear)
            && renderer.foreign.is_none()
    }

    /// `Axis.draw` given the spine extent on the label side.
    pub fn draw(&mut self, renderer: &mut Renderer, ctx: &AxisCtx, clip: &ClipCtx, spine_bb: impl FnOnce(&mut Axis) -> Bbox) {
        renderer.artist_start();
        if !self.visible {
            return;
        }
        renderer.open_group("matplotlib.axis", None);
        // One tick update and one tick-label bbox pass serve the tick
        // draw, _update_label_position (whose "sibling" boxes are this
        // axis again) and the spine-extent closure (via the epoch cache).
        let epoch = self.begin_epoch();
        let sel = self.update_ticks(ctx);
        let plan = if renderer.disabled { None } else { self.plan_fast_ticks(renderer, ctx, clip, &sel) };
        let (plan, tlb) = match plan {
            Some((plan, bb)) => (Some(plan), bb),
            None => (None, None),
        };
        let name = if self.is_x { "xtick" } else { "ytick" };
        let (tlb1, tlb2) = if plan.is_none() && self.fixed_labels(renderer) {
            // 0.1.0 fixed-label fast path (small axes; mass ticks take the
            // plan above): collect extents during the draw, laying each
            // tick label out just once.
            let mut boxes = [Vec::new(), Vec::new()];
            for t in self.ticks_iter(&sel) {
                t.draw_labels(renderer, ctx.trans, clip, name, Some(&mut boxes));
            }
            let [b1, b2] = boxes;
            let sbb = spine_bb(self);
            self.update_label_position(&b1, &b2, sbb, ctx.dpi);
            (b1, b2)
        } else {
            let (tlb1, tlb2) = match tlb {
                Some(bb) => bb,
                None => self.ticklabel_bboxes(&sel, renderer, ctx.trans),
            };
            match &plan {
                Some(plan) => self.draw_fast_ticks(plan, renderer, ctx, clip),
                None => {
                    for t in self.ticks_iter(&sel) {
                        t.draw(renderer, ctx.trans, clip, name);
                    }
                }
            }
            let sbb = spine_bb(self);
            self.update_label_position(&tlb1, &tlb2, sbb, ctx.dpi);
            (tlb1, tlb2)
        };
        self.label.lk().draw(renderer, ctx.trans, clip);
        self.update_offset_text_position(&tlb1, &tlb2, ctx.axes_bbox, ctx.dpi);
        let off = self.major_formatter.get_offset();
        self.offset_text.lk().text = off;
        self.offset_text.lk().draw(renderer, ctx.trans, clip);
        self.end_epoch(epoch);
        renderer.close_group("matplotlib.axis");
    }

    /// `get_tightbbox`.
    pub fn get_tightbbox(&mut self, renderer: &mut Renderer, ctx: &AxisCtx, spine_bb: impl FnOnce(&mut Axis) -> Bbox, for_layout_only: bool) -> Option<Bbox> {
        if !self.visible {
            return None;
        }
        let epoch = self.begin_epoch();
        let sel = self.update_ticks(ctx);
        // Mass-tick label extents from cached templates when available
        // (extents are still computed for every label; nothing is
        // skipped, only the repeated layout is cached). Otherwise one
        // bbox pass serves both label position and the returned boxes:
        // fixed labels (0.1.0) need no second update, and the epoch
        // dedup covers the general case.
        let plan = self.plan_fast_ticks(renderer, ctx, &ClipCtx { axes_bbox: Some(ctx.axes_bbox), trans: ctx.trans }, &sel);
        let (tlb1, tlb2) = match plan {
            Some((_, Some(bb))) => bb,
            _ => self.ticklabel_bboxes(&sel, renderer, ctx.trans),
        };
        let sbb = spine_bb(self);
        self.update_label_position(&tlb1, &tlb2, sbb, ctx.dpi);
        self.update_offset_text_position(&tlb1, &tlb2, ctx.axes_bbox, ctx.dpi);
        let off = self.major_formatter.get_offset();
        self.offset_text.lk().text = off;
        let mut bboxes: Vec<Bbox> = Vec::new();
        {
            let o = self.offset_text.lk();
            if o.base.visible {
                bboxes.push(o.get_window_extent(renderer, ctx.trans));
            }
        }
        bboxes.extend(tlb1);
        bboxes.extend(tlb2);
        {
            let l = self.label.lk();
            if l.base.visible {
                let mut bb = l.get_window_extent(renderer, ctx.trans);
                if for_layout_only {
                    if self.is_x && bb.width() > 0.0 {
                        bb.x0 = (bb.x0 + bb.x1) / 2.0 - 0.5;
                        bb.x1 = bb.x0 + 1.0;
                    }
                    if !self.is_x && bb.height() > 0.0 {
                        bb.y0 = (bb.y0 + bb.y1) / 2.0 - 0.5;
                        bb.y1 = bb.y0 + 1.0;
                    }
                }
                bboxes.push(bb);
            }
        }
        let bboxes: Vec<Bbox> = bboxes.into_iter().filter(|b| b.is_finite()).collect();
        self.end_epoch(epoch);
        if bboxes.is_empty() {
            None
        } else {
            Some(Bbox::union(&bboxes))
        }
    }

    pub fn label_text(&self) -> String {
        self.label.lk().text.clone()
    }
}

/// Weight helper for tick label font defaults.
pub fn weight_of(n: &NumOrName) -> i32 {
    n.weight()
}

/// Locator nonsingular for autoscaling (`axis.get_major_locator().nonsingular`).
pub fn locator_nonsingular(axis: &Axis, v0: f64, v1: f64, ctx: &AxisCtx) -> (f64, f64) {
    let info = axis.axis_info(ctx);
    axis.major_locator.nonsingular(v0, v1, &info)
}

/// Transform used for an axis (`axis.get_transform()`), as a 2-D transform.
pub fn axis_transform_1d(axis: &Axis) -> Transform {
    match axis.scale.transform() {
        None => Transform::identity(),
        Some(t) => {
            if axis.is_x {
                Transform::Separable(Some(t), None)
            } else {
                Transform::Separable(None, Some(t))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mass-tick fast path.
//
// When an axis draws hundreds of ticks whose gridlines, tick marks and
// labels all share one style (per major/minor set), drawing each tick
// artist separately re-rasterizes the same segment/marker/glyphs thousands
// of times.  Instead, per set:
//
// * gridlines become a recorded cover stamp (see `CoverStamp`) replayed at
//   integer offsets; over the interior rows/columns where the stamp
//   pattern is constant and no tick mark or label can reach, all
//   gridlines are applied as per-column/row blend sequences in draw
//   order (exact sequential blending, simulated per distinct initial
//   pixel).  The boundary rows/columns are replayed per tick, interleaved
//   with marks and labels exactly as the original draw order.
// * tick marks become one marker stamp per set/side, stamped per tick.
// * tick labels use cached layout+shaping templates (by style and text)
//   and the renderer's glyph bitmap cache; their window extents come
//   from the same templates, so tight-bbox layout needs no re-layout.
//
// Anything that does not fit (non-uniform styles, clip paths, sketches,
// rotated/math text, custom transforms or data, ...) falls back per
// component to the original per-tick draw, in the original order.  The
// fast path is Agg-only; foreign (vector) renderers keep the original
// path with its groups and per-artist calls.

/// A tick label's layout and shaped glyphs, independent of its position.
struct LabelTemplate {
    bbox: Bbox,
    line_xy: (f64, f64),
    glyphs: Vec<GlyphDraw>,
    fonts: Vec<Arc<crate::font::FontData>>,
}

#[derive(Default)]
struct LabelCache {
    /// style fingerprint -> text -> template
    map: HashMap<u64, HashMap<String, Arc<LabelTemplate>, super::FastBuildHasher>, super::FastBuildHasher>,
}

impl std::fmt::Debug for LabelCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabelCache").field("styles", &self.map.len()).finish()
    }
}

struct GridPlan {
    stamps: Vec<CoverStamp>,
    stamp_idx: Vec<usize>,
    offsets: Vec<i32>,
    draw: Vec<bool>,
    clip: (i32, i32, i32, i32),
    interior: Option<(i32, i32)>,
}

struct MarkPlan {
    stamp: MarkerStamp,
    cliprect: Option<[f64; 4]>,
    points: Vec<(i32, i32)>,
}

struct LabelPlan {
    gc: GcState,
    anchors: Vec<(f64, f64)>,
    templates: Vec<Option<Arc<LabelTemplate>>>,
    bboxes: Vec<Option<Bbox>>,
    /// missing-glyph warnings from templates built for this plan, to be
    /// recorded on the calling thread (planning may run on workers)
    notes: Vec<(Vec<u32>, String)>,
}

enum GridMode {
    Skip,
    Original,
    Fast(Box<GridPlan>),
}
enum MarkMode {
    Skip,
    Original,
    Fast(Box<MarkPlan>),
}
enum LabelMode {
    Skip,
    Original,
    Fast(Box<LabelPlan>),
}

struct TickSetPlan {
    major: bool,
    indices: Vec<usize>,
    grid: GridMode,
    mark1: MarkMode,
    mark2: MarkMode,
    label1: LabelMode,
    label2: LabelMode,
}

struct FastPlan {
    vertical: bool,
    sets: Vec<TickSetPlan>,
    /// interior rows (vertical) or columns (horizontal) drawn batched
    interior: Option<(i32, i32)>,
}

fn line_style_eq(a: &Line2D, b: &Line2D) -> bool {
    a.base.visible == b.base.visible
        && a.base.alpha == b.base.alpha
        && a.base.clip_on == b.base.clip_on
        && a.base.clip_box == b.base.clip_box
        && a.base.clip_path.is_none() == b.base.clip_path.is_none()
        && a.base.snap == b.base.snap
        && a.base.sketch == b.base.sketch
        && a.base.transform == b.base.transform
        && a.base.in_layout == b.base.in_layout
        && a.linewidth == b.linewidth
        && a.linestyle == b.linestyle
        && a.dash_pattern == b.dash_pattern
        && a.color == b.color
        && a.gapcolor == b.gapcolor
        && a.markersize == b.markersize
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
        && a.marker.spec == b.marker.spec
        && a.marker.fillstyle == b.marker.fillstyle
        && a.marker.user_transform == b.marker.user_transform
        && a.marker.user_capstyle == b.marker.user_capstyle
        && a.marker.user_joinstyle == b.marker.user_joinstyle
        && a.marker.path == b.marker.path
        && a.marker.transform == b.marker.transform
        && a.marker.alt_path == b.marker.alt_path
        && a.marker.alt_transform == b.marker.alt_transform
        && a.marker.snap_threshold == b.marker.snap_threshold
        && a.marker.joinstyle == b.marker.joinstyle
        && a.marker.capstyle == b.marker.capstyle
        && a.marker.filled == b.marker.filled
        && a.marker.is_nothing == b.marker.is_nothing
        && a.marker.is_pixel == b.marker.is_pixel
}

fn text_style_eq(a: &Text, b: &Text) -> bool {
    a.base.visible == b.base.visible
        && a.base.alpha == b.base.alpha
        && a.base.clip_on == b.base.clip_on
        && a.base.clip_box == b.base.clip_box
        && a.base.clip_path.is_none() == b.base.clip_path.is_none()
        && a.base.snap == b.base.snap
        && a.base.transform == b.base.transform
        && a.base.in_layout == b.base.in_layout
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

/// Whether *spec* is the expected tick transform for this axis/component.
fn tick_transform_ok(is_x: bool, spec: &TSpec, which: u8) -> bool {
    // which: 0 grid, 1 tick1, 2 tick2, 3 label1, 4 label2
    match (is_x, which, spec) {
        (true, 0, TSpec::XAxis(Which::Grid)) => true,
        (true, 1, TSpec::XAxis(Which::Tick1)) => true,
        (true, 2, TSpec::XAxis(Which::Tick2)) => true,
        (true, 3, TSpec::XText1(_)) => true,
        (true, 4, TSpec::XText2(_)) => true,
        (false, 0, TSpec::YAxis(Which::Grid)) => true,
        (false, 1, TSpec::YAxis(Which::Tick1)) => true,
        (false, 2, TSpec::YAxis(Which::Tick2)) => true,
        (false, 3, TSpec::YText1(_)) => true,
        (false, 4, TSpec::YText2(_)) => true,
        _ => false,
    }
}

/// The data-coordinate point of a tick component at location *loc*
/// (which: 0/1 = span start/end or side 1/2 anchor).
fn tick_point(is_x: bool, loc: f64, end: f64) -> (f64, f64) {
    if is_x {
        (loc, end)
    } else {
        (end, loc)
    }
}


/// Build one tick label template: the layout of `Text::get_layout` for a
/// single unrotated line and the shaped glyphs, from one shaping (the
/// layout metrics and the glyph items used to shape the text twice).
/// Returns the template and the missing-glyph warning data (codepoints
/// and font names) the metrics call would have recorded.
fn make_label_template(
    rep: &Text,
    height_metrics: Option<(f64, f64, f64)>,
    font: Option<&super::fonts::ResolvedFont>,
    fts: Option<&[crate::font::FtFont]>,
    text: &str,
) -> (Arc<LabelTemplate>, Vec<u32>, String) {
    let (clean, _ismath) = rep.preprocess_math(text);
    let (glyphs, fonts, w, h, dd, missing, names) = match (font, fts) {
        (Some(font), Some(fts)) => {
            let refs: Vec<&crate::font::FtFont> = fts.iter().collect();
            let warn: Vec<bool> = (0..fts.len()).map(|i| Some(i) == font.last_resort).collect();
            let cps: Vec<u32> = clean.chars().map(|c| c as u32).collect();
            let (items, adv, bbox, missing, seen) =
                crate::font::face::layout_and_metrics_with_fallbacks(&refs, &cps, &warn);
            let names = seen.iter().map(|&i| fts[i].sfnt().family_name.clone()).collect::<Vec<_>>().join(", ");
            let glyphs = items
                .into_iter()
                .map(|(f, gid, dx, dy)| GlyphDraw { font: f, size: rep.fontproperties.size, gid, slant: 0.0, extend: 1.0, dx, dy })
                .collect();
            (
                glyphs,
                font.fonts.clone(),
                adv as f64 / 64.0,
                (bbox.y_max - bbox.y_min) as f64 / 64.0,
                (-bbox.y_min) as f64 / 64.0,
                missing,
                names,
            )
        }
        _ => (Vec::new(), Vec::new(), 0.0, 0.0, 0.0, Vec::new(), String::new()),
    };
    // Text::get_layout for one line at angle 0 (see text.rs): the line
    // gap is 0, the multialignment offset is 0, and the rotated corners
    // are the horizontal ones.
    let (min_ascent, min_descent) = match height_metrics {
        Some((a, d, _)) => (a, d),
        None => (0.0, 0.0),
    };
    let mut d = dd;
    let mut a = h - d;
    match rep.linespacing {
        None => {
            a = super::text::pymax(a, min_ascent);
            d = super::text::pymax(d, min_descent);
        }
        Some(ls) => {
            let line_height = ls * (min_ascent + min_descent);
            let leading = line_height - (a + d);
            a += leading / 2.0;
            d += leading / 2.0;
        }
    }
    let baseline = a;
    let descent = d;
    let (xmin, xmax) = (super::text::pymin(0.0, w), super::text::pymax(0.0, w));
    let (ymin, ymax) = (super::text::pymin(-a - d, 0.0), super::text::pymax(-a - d, 0.0));
    let (width_rot, height_rot) = (xmax - xmin, ymax - ymin);
    let (offsetx, offsety) = if rep.rotation_mode != "anchor" {
        // ha_for_angle(0) and va_for_angle(0) are both "center".
        let halign = if rep.rotation_mode == "xtick" { "center" } else { rep.ha.as_str() };
        let valign = if rep.rotation_mode == "ytick" { "center" } else { rep.va.as_str() };
        let offsetx = match halign {
            "left" => xmin,
            "right" => xmax,
            _ => (xmin + xmax) / 2.0,
        };
        let offsety = match valign {
            "bottom" => ymin,
            "top" => ymax,
            "center" => (ymin + ymax) / 2.0,
            "baseline" => ymin + descent,
            _ => ymin + height_rot - baseline / 2.0,
        };
        (offsetx, offsety)
    } else {
        let ox = match rep.ha.as_str() {
            "left" => 0.0,
            "right" => w,
            _ => (0.0 + w) / 2.0,
        };
        let oy = match rep.va.as_str() {
            "bottom" => -a - d,
            "top" => 0.0,
            "center" => (-a - d + 0.0) / 2.0,
            "baseline" => 0.0 - baseline,
            _ => 0.0 - baseline / 2.0,
        };
        (ox, oy)
    };
    let bbox = Bbox::from_bounds(xmin - offsetx, ymin - offsety, width_rot, height_rot);
    let line_xy = (0.0 - offsetx, -a - offsety);
    (Arc::new(LabelTemplate { bbox, line_xy, glyphs, fonts }), missing, names)
}

impl Axis {
    /// Plan the mass-tick fast path for the selected ticks, if it applies.
    /// Returns the plan and, when every visible label is fast/skipped,
    /// the tick label bboxes (label1, label2) in `ticklabel_bboxes`
    /// order.  Draws nothing.
    fn plan_fast_ticks(
        &mut self,
        renderer: &mut Renderer,
        ctx: &AxisCtx,
        clip: &ClipCtx,
        sel: &(Vec<usize>, Vec<usize>),
    ) -> Option<(FastPlan, Option<(Vec<Bbox>, Vec<Bbox>)>)> {
        const MIN_TICKS: usize = 256;
        if renderer.foreign.is_some() {
            return None;
        }
        let total = sel.0.len() + sel.1.len();
        if total < MIN_TICKS {
            return None;
        }
        let mut sets = Vec::new();
        let mut visible_total = 0usize;
        for (major, indices) in [(true, &sel.0), (false, &sel.1)] {
            if indices.is_empty() {
                continue;
            }
            let ticks = if major { self.major_ticks.as_deref() } else { self.minor_ticks.as_deref() }?;
            if indices.iter().any(|&i| !ticks[i].visible) {
                return None;
            }
            let visible: Vec<usize> = indices.clone();
            visible_total += visible.len();
            let mut set = self.plan_tick_set(renderer, ctx, clip, major, visible)?;
            for label in [&mut set.label1, &mut set.label2] {
                if let LabelMode::Fast(l) = label {
                    for (missing, names) in l.notes.drain(..) {
                        super::renderer::note_missing_glyph_names(missing, names);
                    }
                }
            }
            sets.push(set);
        }
        if visible_total < MIN_TICKS || sets.is_empty() {
            return None;
        }
        // Interior batching: only when every visible gridline is fast
        // (same clip) and every visible mark/label is fast or skipped,
        // so their reach into the grid area is known exactly.
        let vertical = self.is_x;
        let mut interior: Option<(i32, i32)> = None;
        let mut batch_ok = true;
        let mut grid_clip: Option<(i32, i32, i32, i32)> = None;
        for set in &sets {
            match &set.grid {
                GridMode::Skip => {}
                GridMode::Original => batch_ok = false,
                GridMode::Fast(g) => {
                    match grid_clip {
                        None => grid_clip = Some(g.clip),
                        Some(c) if c != g.clip => batch_ok = false,
                        _ => {}
                    }
                    match (interior, g.interior) {
                        (_, None) => batch_ok = false,
                        (None, Some(r)) => interior = Some(r),
                        (Some(a), Some(b)) => interior = Some((a.0.max(b.0), a.1.min(b.1))),
                    }
                }
            }
            for m in [&set.mark1, &set.mark2] {
                if matches!(m, MarkMode::Original) {
                    batch_ok = false;
                }
            }
            for l in [&set.label1, &set.label2] {
                if matches!(l, LabelMode::Original) {
                    batch_ok = false;
                }
            }
        }
        if batch_ok {
            if let Some(range) = interior {
                // Exclude rows/columns tick marks or labels can reach.
                let h = renderer.height;
                let (mut lo, mut hi) = range;
                for set in &sets {
                    for (side, mark, label) in [(1u8, &set.mark1, &set.label1), (2u8, &set.mark2, &set.label2)] {
                        // reach: display coordinate nearest the axes
                        // interior (top of side-1 elements for x, etc.)
                        let mut reach: Option<f64> = None;
                        if let MarkMode::Fast(m) = mark {
                            let b = m.stamp.bounds();
                            if b.0 <= b.2 && b.1 <= b.3 {
                                for &(dx, dy) in &m.points {
                                    let r = if vertical {
                                        if side == 1 { h - (b.1 + dy) as f64 } else { h - (b.3 + dy + 1) as f64 }
                                    } else if side == 1 {
                                        (b.2 + dx + 1) as f64
                                    } else {
                                        (b.0 + dx) as f64
                                    };
                                    reach = Some(match reach {
                                        None => r,
                                        Some(old) => {
                                            if side == 1 { old.max(r) } else { old.min(r) }
                                        }
                                    });
                                }
                            }
                        }
                        if let LabelMode::Fast(l) = label {
                            for bb in l.bboxes.iter().flatten() {
                                let r = if vertical {
                                    if side == 1 { bb.y1 } else { bb.y0 }
                                } else if side == 1 {
                                    bb.x1
                                } else {
                                    bb.x0
                                };
                                if r.is_finite() {
                                    reach = Some(match reach {
                                        None => r,
                                        Some(old) => {
                                            if side == 1 { old.max(r) } else { old.min(r) }
                                        }
                                    });
                                }
                            }
                        }
                        if let Some(r) = reach {
                            if vertical {
                                if side == 1 {
                                    hi = hi.min((h - r).floor() as i32);
                                } else {
                                    lo = lo.max((h - r).ceil() as i32 + 1);
                                }
                            } else if side == 1 {
                                lo = lo.max(r.floor() as i32 + 2);
                            } else {
                                hi = hi.min(r.ceil() as i32 - 1);
                            }
                        }
                    }
                }
                interior = if hi - lo >= 8 { Some((lo, hi)) } else { None };
            }
        } else {
            interior = None;
        }
        // Tick label bboxes, if all labels are fast/skipped.
        let mut bboxes = Some((Vec::new(), Vec::new()));
        for set in &sets {
            for (label, out) in [(&set.label1, 0), (&set.label2, 1)] {
                match label {
                    LabelMode::Skip => {}
                    LabelMode::Original => bboxes = None,
                    LabelMode::Fast(l) => {
                        if let Some(bb) = &mut bboxes {
                            let v = if out == 0 { &mut bb.0 } else { &mut bb.1 };
                            v.extend(l.bboxes.iter().flatten().copied());
                        }
                    }
                }
            }
        }
        Some((FastPlan { vertical, sets, interior }, bboxes))
    }

    fn plan_tick_set(
        &self,
        renderer: &mut Renderer,
        ctx: &AxisCtx,
        clip: &ClipCtx,
        major: bool,
        indices: Vec<usize>,
    ) -> Option<TickSetPlan> {
        let ticks = if major { self.major_ticks.as_deref() } else { self.minor_ticks.as_deref() }?;
        let locs: Vec<f64> = indices.iter().map(|&i| ticks[i].loc).collect();
        if locs.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // Label anchors on this thread, in one batch: transforming a
        // point can evaluate a scale through the Python scale hook,
        // which needs the GIL the calling thread holds while it waits
        // for the parallel plan below -- a worker doing it deadlocks.
        let anchors = |side: u8| -> Vec<(f64, f64)> {
            let rep_label = if side == 1 { &ticks[indices[0]].label1 } else { &ticks[indices[0]].label2 };
            let transform = ctx.trans.resolve(&rep_label.lk().base.transform);
            let end = if side == 1 { 0.0 } else { 1.0 };
            let pts: Vec<[f64; 2]> = locs
                .iter()
                .map(|&loc| {
                    let p = tick_point(self.is_x, loc, end);
                    [p.0, p.1]
                })
                .collect();
            transform.transform_points(&pts).into_iter().map(|p| (p[0], p[1])).collect()
        };
        let (anchors1, anchors2) = (anchors(1), anchors(2));
        // The five components validate thousands of ticks each and are
        // independent (planning reads the renderer and the ticks, and
        // the label template cache is locked), so plan them in parallel.
        let (grid, mark1, mark2, label1, label2) = if indices.len() < 1024 {
            (
                self.plan_grid(renderer, ctx, clip, ticks, &indices, &locs),
                self.plan_mark(renderer, ctx, clip, ticks, &indices, &locs, 1),
                self.plan_mark(renderer, ctx, clip, ticks, &indices, &locs, 2),
                self.plan_label(renderer, ctx, ticks, &indices, &locs, 1, anchors1),
                self.plan_label(renderer, ctx, ticks, &indices, &locs, 2, anchors2),
            )
        } else {
            let slots: (
                Mutex<Option<GridMode>>,
                Mutex<Option<MarkMode>>,
                Mutex<Option<MarkMode>>,
                Mutex<Option<LabelMode>>,
                Mutex<Option<LabelMode>>,
            ) = Default::default();
            let renderer_ref: &Renderer = renderer;
            crate::pool::for_each(crate::pool::threads(), (0..5).collect(), |task| match task {
                0 => *slots.0.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(self.plan_grid(renderer_ref, ctx, clip, ticks, &indices, &locs)),
                1 => *slots.1.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(self.plan_mark(renderer_ref, ctx, clip, ticks, &indices, &locs, 1)),
                2 => *slots.2.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(self.plan_mark(renderer_ref, ctx, clip, ticks, &indices, &locs, 2)),
                3 => *slots.3.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(self.plan_label(renderer_ref, ctx, ticks, &indices, &locs, 1, anchors1.clone())),
                _ => *slots.4.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(self.plan_label(renderer_ref, ctx, ticks, &indices, &locs, 2, anchors2.clone())),
            });
            (
                slots.0.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap(),
                slots.1.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap(),
                slots.2.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap(),
                slots.3.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap(),
                slots.4.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap(),
            )
        };
        Some(TickSetPlan { major, indices, grid, mark1, mark2, label1, label2 })
    }

    fn plan_grid(
        &self,
        renderer: &Renderer,
        ctx: &AxisCtx,
        clip: &ClipCtx,
        ticks: &[Tick],
        indices: &[usize],
        locs: &[f64],
    ) -> GridMode {
        let rep = ticks[indices[0]].gridline.lk().clone();
        if !rep.base.visible {
            // skip only if all invisible
            let all_invisible = indices.iter().all(|&i| !ticks[i].gridline.lk().base.visible);
            return if all_invisible { GridMode::Skip } else { GridMode::Original };
        }
        let eligible = rep.linestyle != "None"
            && rep.linewidth > 0.0
            && rep.base.clip_path.is_none()
            && rep.base.sketch.is_none()
            && !(rep.is_dashed() && rep.gapcolor.is_some())
            && tick_transform_ok(self.is_x, &rep.base.transform, 0);
        if !eligible {
            return GridMode::Original;
        }
        // Uniformity, data pattern, and Agg-space segment positions.
        let transform = ctx.trans.resolve(&rep.base.transform);
        let affine = TransAffine::from_matrix(&transform.get_affine());
        let mut agg_axis: Vec<f64> = Vec::with_capacity(indices.len());
        let mut span_agg: Option<(f64, f64)> = None;
        for (k, &i) in indices.iter().enumerate() {
            let g = ticks[i].gridline.lk();
            if !line_style_eq(&g, &rep) {
                return GridMode::Original;
            }
            let loc = locs[k];
            let data_ok = if self.is_x {
                g.xorig == [loc] && g.yorig == [0.0, 1.0]
            } else {
                g.yorig == [loc] && g.xorig == [0.0, 1.0]
            };
            if !data_ok {
                return GridMode::Original;
            }
            drop(g);
            let p0 = tick_point(self.is_x, loc, 0.0);
            let p1 = tick_point(self.is_x, loc, 1.0);
            let n0 = transform.transform_non_affine(p0.0, p0.1);
            let n1 = transform.transform_non_affine(p1.0, p1.1);
            let a0 = renderer.agg.agg_point(&affine, [n0.0, n0.1]);
            let a1 = renderer.agg.agg_point(&affine, [n1.0, n1.1]);
            let (axis0, axis1, span) = if self.is_x { (a0.0, a1.0, (a0.1, a1.1)) } else { (a0.1, a1.1, (a0.0, a1.0)) };
            if axis0 != axis1 || !axis0.is_finite() {
                return GridMode::Original;
            }
            match span_agg {
                None => span_agg = Some(span),
                Some(s) if s != span => return GridMode::Original,
                _ => {}
            }
            agg_axis.push(axis0);
        }
        let gc_state = rep.stroke_gc(clip);
        let mut gc = gc_state.to_agg();
        let clip_rect = renderer.agg.clip_buffer_rect(gc.cliprect);
        let canvas_axis = if self.is_x { renderer.agg.width as f64 } else { renderer.agg.height as f64 };
        let draw: Vec<bool> = agg_axis.iter().map(|&a| a >= 0.0 && a <= canvas_axis).collect();
        if !draw.iter().any(|&d| d) {
            return GridMode::Skip;
        }
        let snap = gc.snap_mode != crate::backend::path_converters::SnapMode::False;
        // Group ticks by stamp variant; pick a template tick per variant.
        const MAX_VARIANTS: usize = 64;
        let mut variant_keys: Vec<u64> = Vec::new();
        let mut stamp_idx = vec![0usize; indices.len()];
        for (k, &a) in agg_axis.iter().enumerate() {
            let key = if snap { 0 } else { (a - a.floor()).to_bits() };
            match variant_keys.iter().position(|&v| v == key) {
                Some(v) => stamp_idx[k] = v,
                None => {
                    if variant_keys.len() >= MAX_VARIANTS {
                        return GridMode::Original;
                    }
                    stamp_idx[k] = variant_keys.len();
                    variant_keys.push(key);
                }
            }
        }
        // Expand the template clip on the axis of movement.
        if let Some(cr) = &mut gc.cliprect {
            if self.is_x {
                cr[0] = 0.0;
                cr[2] = renderer.agg.width as f64;
            } else {
                cr[1] = 0.0;
                cr[3] = renderer.agg.height as f64;
            }
        }
        let sp = super::lines::simplify_params();
        let mut stamps: Vec<CoverStamp> = Vec::new();
        let mut template_axis: Vec<f64> = Vec::new();
        for v in 0..variant_keys.len() {
            let Some(k) = (0..indices.len()).find(|&k| stamp_idx[k] == v && draw[k]) else {
                // No tick of this variant is on canvas; a dummy stamp
                // (never drawn: draw flags are false for the variant).
                stamps.push(CoverStamp::empty());
                template_axis.push(0.0);
                continue;
            };
            let loc = locs[k];
            let verts = [tick_point(self.is_x, loc, 0.0), tick_point(self.is_x, loc, 1.0)];
            let verts: Vec<[f64; 2]> = verts
                .iter()
                .map(|&(x, y)| {
                    let p = transform.transform_non_affine(x, y);
                    [p.0, p.1]
                })
                .collect();
            let Some(stamp) = renderer.agg.record_cover_stamp(&gc, &verts, None, sp.simplify, sp.threshold, &affine) else {
                return GridMode::Original;
            };
            if stamp.is_empty() {
                return GridMode::Original;
            }
            stamps.push(stamp);
            template_axis.push(agg_axis[k]);
        }
        let mut offsets = vec![0i32; indices.len()];
        for k in 0..indices.len() {
            if !draw[k] {
                continue;
            }
            let t = template_axis[stamp_idx[k]];
            offsets[k] = if snap {
                (agg_axis[k] + 0.5).floor() as i32 - (t + 0.5).floor() as i32
            } else {
                let off = (agg_axis[k] - t).round();
                if agg_axis[k] != t + off {
                    return GridMode::Original;
                }
                off as i32
            };
        }
        let interior = stamps
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| s.interior_range(self.is_x).map(|(r, _)| r))
            .fold(Some((i32::MIN, i32::MAX)), |acc, r| match (acc, r) {
                (Some(a), Some(b)) => Some((a.0.max(b.0), a.1.min(b.1))),
                _ => None,
            })
            .filter(|r| r.1 - r.0 >= 8);
        GridMode::Fast(Box::new(GridPlan { stamps, stamp_idx, offsets, draw, clip: clip_rect, interior }))
    }

    fn plan_mark(
        &self,
        renderer: &Renderer,
        ctx: &AxisCtx,
        clip: &ClipCtx,
        ticks: &[Tick],
        indices: &[usize],
        locs: &[f64],
        side: u8,
    ) -> MarkMode {
        let rep_line = if side == 1 { &ticks[indices[0]].tick1line } else { &ticks[indices[0]].tick2line };
        let rep = rep_line.lk().clone();
        if !rep.base.visible {
            let all_invisible = indices.iter().all(|&i| {
                let l = if side == 1 { &ticks[i].tick1line } else { &ticks[i].tick2line };
                !l.lk().base.visible
            });
            return if all_invisible { MarkMode::Skip } else { MarkMode::Original };
        }
        if rep.linestyle == "None" && (rep.marker.path.vertices.is_empty() || rep.markersize <= 0.0) {
            let uniform = indices.iter().all(|&i| {
                let l = if side == 1 { &ticks[i].tick1line } else { &ticks[i].tick2line };
                line_style_eq(&l.lk(), &rep)
            });
            return if uniform { MarkMode::Skip } else { MarkMode::Original };
        }
        let eligible = rep.linestyle == "None"
            && rep.marker.alt_path.is_none()
            && rep.base.clip_path.is_none()
            && rep.base.sketch.is_none()
            && tick_transform_ok(self.is_x, &rep.base.transform, side);
        if !eligible {
            return MarkMode::Original;
        }
        let transform = ctx.trans.resolve(&rep.base.transform);
        let affine = TransAffine::from_matrix(&transform.get_affine());
        let end = if side == 1 { 0.0 } else { 1.0 };
        let mut points = Vec::with_capacity(indices.len());
        for (k, &i) in indices.iter().enumerate() {
            let l = if side == 1 { &ticks[i].tick1line } else { &ticks[i].tick2line };
            let line = l.lk();
            if !line_style_eq(&line, &rep) {
                return MarkMode::Original;
            }
            let loc = locs[k];
            let data_ok = if self.is_x {
                line.xorig == [loc] && line.yorig == [end]
            } else {
                line.yorig == [loc] && line.xorig == [end]
            };
            if !data_ok {
                return MarkMode::Original;
            }
            drop(line);
            let p = tick_point(self.is_x, loc, end);
            let np = transform.transform_non_affine(p.0, p.1);
            points.push(renderer.agg.marker_position(&affine, [np.0, np.1]));
        }
        let plan = rep.marker_plan(renderer, clip);
        let gc = plan.gc.to_agg();
        let face = plan.gc.face(Some(plan.face), false);
        let stamp = renderer.agg.prepare_markers(&gc, &rep.marker.path, &TransAffine::from_matrix(&plan.trans), face);
        MarkMode::Fast(Box::new(MarkPlan { stamp, cliprect: gc.cliprect, points }))
    }

    fn plan_label(
        &self,
        renderer: &Renderer,
        ctx: &AxisCtx,
        ticks: &[Tick],
        indices: &[usize],
        locs: &[f64],
        side: u8,
        anchors: Vec<(f64, f64)>,
    ) -> LabelMode {
        let rep_label = if side == 1 { &ticks[indices[0]].label1 } else { &ticks[indices[0]].label2 };
        let rep = rep_label.lk().clone();
        if !rep.base.visible {
            let all_invisible = indices.iter().all(|&i| {
                let l = if side == 1 { &ticks[i].label1 } else { &ticks[i].label2 };
                !l.lk().base.visible
            });
            return if all_invisible { LabelMode::Skip } else { LabelMode::Original };
        }
        let eligible = rep.rotation == 0.0
            && !rep.usetex
            && !rep.wrap
            && rep.bbox_patch.is_none()
            && rep.base.clip_path.is_none()
            && (rep.base.clip_box == ClipBoxSpec::None || !rep.base.clip_on)
            && tick_transform_ok(self.is_x, &rep.base.transform, side + 2);
        if !eligible {
            return LabelMode::Original;
        }
        // Style fingerprint for the template cache.
        let fingerprint = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            rep.fontproperties.hash(&mut h);
            rep.ha.hash(&mut h);
            rep.va.hash(&mut h);
            rep.multialignment.hash(&mut h);
            rep.rotation_mode.hash(&mut h);
            rep.linespacing.map(|v| v.to_bits()).hash(&mut h);
            rep.parse_math.hash(&mut h);
            ctx.dpi.to_bits().hash(&mut h);
            super::rc::rc_version().hash(&mut h);
            h.finish()
        };
        let end = if side == 1 { 0.0 } else { 1.0 };
        let mut templates: Vec<Option<Arc<LabelTemplate>>> = Vec::with_capacity(indices.len());
        let mut notes: Vec<(Vec<u32>, String)> = Vec::new();
        // (position, text) of labels whose template is not cached yet
        let mut misses: Vec<(usize, String)> = Vec::new();
        // One lock of the template cache for the whole plan (it was taken
        // per label).
        let cache = self.label_cache.lock().unwrap_or_else(|e| e.into_inner());
        let cached = cache.map.get(&fingerprint);
        for (k, &i) in indices.iter().enumerate() {
            let l = if side == 1 { &ticks[i].label1 } else { &ticks[i].label2 };
            let anchor = anchors[k];
            if !anchor.0.is_finite() || !anchor.1.is_finite() {
                return LabelMode::Original;
            }
            let t = l.lk();
            let loc = locs[k];
            let data_ok = if self.is_x { t.x == loc && t.y == end } else { t.y == loc && t.x == end };
            if !text_style_eq(&t, &rep) || !data_ok {
                return LabelMode::Original;
            }
            if t.text.is_empty() {
                templates.push(None);
            } else if t.text.contains('\n') || t.text.contains('$') {
                return LabelMode::Original;
            } else if let Some(template) = cached.and_then(|m| m.get(t.text.as_str())) {
                templates.push(Some(template.clone()));
            } else {
                misses.push((k, t.text.clone()));
                templates.push(None);
            }
        }
        drop(cache);
        if !misses.is_empty() {
            // Build each distinct missing template once, in parallel:
            // the first draw of a mass-tick figure otherwise shapes ten
            // thousand labels one after another (twice each, for the
            // layout metrics and the glyphs).
            let mut distinct: Vec<String> = Vec::new();
            let mut distinct_of: Vec<usize> = Vec::with_capacity(misses.len());
            {
                let mut index: HashMap<&str, usize, super::FastBuildHasher> = HashMap::default();
                for (_, text) in &misses {
                    let d = *index.entry(text.as_str()).or_insert_with(|| {
                        distinct.push(text.clone());
                        distinct.len() - 1
                    });
                    distinct_of.push(d);
                }
            }
            let font = super::fonts::resolve_font(&rep.fontproperties);
            let height_metrics = rep.font_height_metrics(ctx.dpi);
            let built: Vec<Mutex<Option<(Arc<LabelTemplate>, Vec<u32>, String)>>> =
                (0..distinct.len()).map(|_| Mutex::new(None)).collect();
            let threads = crate::pool::threads();
            let nchunks = if distinct.len() < 64 { 1 } else { (threads * 4).min(distinct.len()) };
            let chunk_len = distinct.len().div_ceil(nchunks);
            let chunks: Vec<(usize, usize)> = (0..nchunks)
                .map(|c| (c * chunk_len, ((c + 1) * chunk_len).min(distinct.len())))
                .filter(|(lo, hi)| lo < hi)
                .collect();
            let (rep_ref, font_ref, built_ref, distinct_ref) = (&rep, &font, &built, &distinct);
            let renderer_dpi = renderer.dpi;
            crate::pool::for_each(threads, chunks, |(lo, hi)| {
                let fts = font_ref.as_ref().map(|f| f.ft_fonts(rep_ref.fontproperties.size, renderer_dpi));
                for d in lo..hi {
                    let made = make_label_template(rep_ref, height_metrics, font_ref.as_deref(), fts.as_deref(), &distinct_ref[d]);
                    *built_ref[d].lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
                }
            });
            let mut made: Vec<Arc<LabelTemplate>> = Vec::with_capacity(distinct.len());
            for slot in built {
                let (template, missing, names) = slot.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap();
                if !missing.is_empty() {
                    notes.push((missing, names));
                }
                made.push(template);
            }
            {
                let mut cache = self.label_cache.lock().unwrap_or_else(|e| e.into_inner());
                let total: usize = cache.map.values().map(|m| m.len()).sum();
                if total > 65536 {
                    cache.map.clear();
                }
                let entry = cache.map.entry(fingerprint).or_default();
                for (text, template) in distinct.iter().zip(&made) {
                    entry.insert(text.clone(), template.clone());
                }
            }
            for ((k, _), d) in misses.iter().zip(&distinct_of) {
                templates[*k] = Some(made[*d].clone());
            }
        }
        let bboxes: Vec<Option<Bbox>> = anchors
            .iter()
            .zip(&templates)
            .map(|(anchor, template)| {
                rep.base.in_layout.then(|| match template {
                    Some(t) => t.bbox.translated(anchor.0, anchor.1),
                    None => Bbox::from_bounds(anchor.0, anchor.1, 0.0, 0.0),
                })
            })
            .collect();
        let mut gc = GcState::default();
        gc.set_foreground(rep.color);
        gc.set_alpha(rep.base.alpha);
        gc.antialiased = rep.antialiased;
        gc.snap = rep.base.snap;
        gc.url = rep.base.url.clone();
        LabelMode::Fast(Box::new(LabelPlan { gc, anchors, templates, bboxes, notes }))
    }

    /// The label-band draw of `draw_fast_ticks` (see there): true when it
    /// drew everything (gridline boundaries, marks, labels), false when
    /// it drew nothing and the caller draws per tick as before.  The
    /// gridline interior, if any, has already been drawn by the caller.
    fn try_draw_label_band(&self, plan: &FastPlan, renderer: &mut Renderer, ctx: &AxisCtx, clip: &ClipCtx) -> bool {
        let _ = (ctx, clip);
        // Every component fast or skipped, and enough label glyphs.
        let mut glyph_count = 0usize;
        for set in &plan.sets {
            if matches!(set.grid, GridMode::Original)
                || matches!(set.mark1, MarkMode::Original)
                || matches!(set.mark2, MarkMode::Original)
                || matches!(set.label1, LabelMode::Original)
                || matches!(set.label2, LabelMode::Original)
            {
                return false;
            }
            for label in [&set.label1, &set.label2] {
                if let LabelMode::Fast(l) = label {
                    glyph_count += l.templates.iter().flatten().map(|t| t.glyphs.len()).sum::<usize>();
                }
            }
        }
        if glyph_count < 2048 {
            return false;
        }
        let (canvas_w, canvas_h) = (renderer.agg.width as i32, renderer.agg.height as i32);
        // Resolve every label glyph in draw order (set, tick, side), as
        // the per-tick draw interleaves them.  Resolution, counting and
        // filling run in parallel over chunks of labels; chunk results
        // are merged in order, so each pixel's blend sequence is exact.
        struct Emitted {
            bm: Arc<super::renderer::CachedGlyph>,
            left: i32,
            top: i32,
            color: crate::agg::pixfmt::Rgba8,
        }
        struct Entry<'a> {
            t: &'a LabelTemplate,
            x: f64,
            y: f64,
            color: crate::agg::pixfmt::Rgba8,
            antialiased: bool,
        }
        let mut entries: Vec<Entry> = Vec::new();
        for set in &plan.sets {
            for k in 0..set.indices.len() {
                for label in [&set.label1, &set.label2] {
                    let LabelMode::Fast(l) = label else { continue };
                    let Some(t) = &l.templates[k] else { continue };
                    let color = l.gc.to_agg().color.to_rgba8();
                    if color.is_transparent() {
                        continue;
                    }
                    let (ax, ay) = l.anchors[k];
                    entries.push(Entry {
                        t,
                        x: t.line_xy.0 + ax,
                        y: renderer.height - (t.line_xy.1 + ay),
                        color,
                        antialiased: l.gc.antialiased,
                    });
                }
            }
        }
        let threads = crate::backend::renderer_agg::collection_threads();
        let nchunks = if glyph_count >= 8192 { threads } else { 1 };
        let chunk_len = entries.len().div_ceil(nchunks).max(1);
        let chunks: Vec<&[Entry]> = entries.chunks(chunk_len).collect();
        let (height, dpi) = (renderer.height, renderer.dpi);
        let resolved: std::sync::Mutex<Vec<Option<(Vec<Emitted>, Vec<crate::agg::pixfmt::Rgba8>, Option<(i32, i32, i32, i32)>)>>> =
            std::sync::Mutex::new((0..chunks.len()).map(|_| None).collect());
        crate::pool::for_each(threads, (0..chunks.len()).collect(), |ci| {
            let mut emitted: Vec<Emitted> = Vec::new();
            let mut colors: Vec<crate::agg::pixfmt::Rgba8> = Vec::new();
            let mut rect: Option<(i32, i32, i32, i32)> = None;
            for e in chunks[ci] {
                if !colors.contains(&e.color) {
                    colors.push(e.color);
                }
                for gl in &e.t.glyphs {
                    let Some((bm, left, top)) =
                        super::renderer::glyph_stamp_at(height, dpi, &e.t.fonts, gl, e.x, e.y, e.antialiased)
                    else {
                        continue;
                    };
                    let (x1, y1) = (left + bm.bm.width as i32, top + bm.bm.rows as i32);
                    rect = Some(match rect {
                        None => (left, top, x1, y1),
                        Some(r) => (r.0.min(left), r.1.min(top), r.2.max(x1), r.3.max(y1)),
                    });
                    emitted.push(Emitted { bm, left, top, color: e.color });
                }
            }
            resolved.lock().unwrap_or_else(|e| e.into_inner())[ci] = Some((emitted, colors, rect));
        });
        let mut emitted: Vec<Emitted> = Vec::with_capacity(glyph_count);
        let mut colors: Vec<crate::agg::pixfmt::Rgba8> = Vec::new();
        let mut rect: Option<(i32, i32, i32, i32)> = None;
        for part in resolved.into_inner().unwrap_or_else(|e| e.into_inner()) {
            let (mut part_emitted, part_colors, part_rect) = part.unwrap();
            emitted.append(&mut part_emitted);
            for c in part_colors {
                if !colors.contains(&c) {
                    colors.push(c);
                }
            }
            if let Some(r) = part_rect {
                rect = Some(match rect {
                    None => r,
                    Some(a) => (a.0.min(r.0), a.1.min(r.1), a.2.max(r.2), a.3.max(r.3)),
                });
            }
        }
        let Some(rect) = rect else { return false };
        let rect = (rect.0.max(0), rect.1.max(0), rect.2.min(canvas_w), rect.3.min(canvas_h));
        if rect.2 <= rect.0 || rect.3 <= rect.1 {
            return false;
        }
        // The labels may move after the gridlines and marks only when
        // their rectangle meets neither's.
        let disjoint = |a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)| {
            a.2 <= b.0 || b.2 <= a.0 || a.3 <= b.1 || b.3 <= a.1
        };
        for set in &plan.sets {
            if let GridMode::Fast(g) = &set.grid {
                if g.draw.iter().any(|&d| d) && !disjoint(rect, g.clip) {
                    return false;
                }
            }
            for mark in [&set.mark1, &set.mark2] {
                if let MarkMode::Fast(m) = mark {
                    let b = m.stamp.bounds();
                    if b.0 > b.2 || b.1 > b.3 || m.points.is_empty() {
                        continue;
                    }
                    let (mut dx0, mut dy0, mut dx1, mut dy1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
                    for &(dx, dy) in &m.points {
                        dx0 = dx0.min(dx);
                        dy0 = dy0.min(dy);
                        dx1 = dx1.max(dx);
                        dy1 = dy1.max(dy);
                    }
                    let clip = renderer.agg.marker_clip_rect(m.cliprect);
                    let mr = (
                        (b.0 + dx0).max(clip.0),
                        (b.1 + dy0).max(clip.1),
                        (b.2 + dx1 + 1).min(clip.2),
                        (b.3 + dy1 + 1).min(clip.3),
                    );
                    if mr.2 > mr.0 && mr.3 > mr.1 && !disjoint(rect, mr) {
                        return false;
                    }
                }
            }
        }
        // Count, then fill, each pixel's blend sequence in draw order.
        let (rw, rh) = ((rect.2 - rect.0) as usize, (rect.3 - rect.1) as usize);
        let npix = rw * rh;
        let each_cover = |e: &Emitted, f: &mut dyn FnMut(usize, u8)| {
            let img_w = e.bm.bm.width as usize;
            for &(row, x0, x1) in &e.bm.spans {
                let y = e.top + row;
                if y < rect.1 || y >= rect.3 {
                    continue;
                }
                let start = row as usize * img_w + x0 as usize;
                for (j, &cover) in e.bm.bm.buffer[start..start + (x1 - x0) as usize].iter().enumerate() {
                    let x = e.left + x0 + j as i32;
                    if x < rect.0 || x >= rect.2 {
                        continue;
                    }
                    let alpha = crate::agg::pixfmt::mult_cover(e.color.a, cover);
                    if alpha != 0 {
                        f((y - rect.1) as usize * rw + (x - rect.0) as usize, alpha);
                    }
                }
            }
        };
        let echunk_len = emitted.len().div_ceil(nchunks).max(1);
        let echunks: Vec<&[Emitted]> = emitted.chunks(echunk_len).collect();
        let counts: std::sync::Mutex<Vec<Option<Vec<u32>>>> =
            std::sync::Mutex::new((0..echunks.len()).map(|_| None).collect());
        crate::pool::for_each(threads, (0..echunks.len()).collect(), |ci| {
            let mut c = vec![0u32; npix];
            for e in echunks[ci] {
                each_cover(e, &mut |i, _| c[i] += 1);
            }
            counts.lock().unwrap_or_else(|e| e.into_inner())[ci] = Some(c);
        });
        let counts: Vec<Vec<u32>> = counts
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .map(|c| c.unwrap())
            .collect();
        let mut offsets = vec![0u32; npix + 1];
        for c in &counts {
            for i in 0..npix {
                offsets[i + 1] += c[i];
            }
        }
        for i in 0..npix {
            offsets[i + 1] += offsets[i];
        }
        let total = offsets[npix] as usize;
        // Each chunk's write cursor per pixel: the pixel's offset plus
        // what earlier chunks contributed, preserving draw order.
        let mut cursors: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        let mut running: Vec<u32> = offsets[..npix].to_vec();
        for c in &counts {
            cursors.push(running.clone());
            for i in 0..npix {
                running[i] += c[i];
            }
        }
        // Gridline boundaries and marks, in the original order.
        for set in &plan.sets {
            for k in 0..set.indices.len() {
                if let GridMode::Fast(g) = &set.grid {
                    if g.draw[k] {
                        let (dx, dy) = if plan.vertical { (g.offsets[k], 0) } else { (0, g.offsets[k]) };
                        let stamp = &g.stamps[g.stamp_idx[k]];
                        match plan.interior {
                            None => renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, None, None),
                            Some(interior) => {
                                if plan.vertical {
                                    renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, Some((i32::MIN, interior.0)), None);
                                    renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, Some((interior.1, i32::MAX)), None);
                                } else {
                                    renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, None, Some((i32::MIN, interior.0)));
                                    renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, None, Some((interior.1, i32::MAX)));
                                }
                            }
                        }
                    }
                }
                for mark in [&set.mark1, &set.mark2] {
                    if let MarkMode::Fast(m) = mark {
                        let (dx, dy) = m.points[k];
                        renderer.agg.stamp_marker(&m.stamp, dx, dy, m.cliprect);
                    }
                }
            }
        }
        if colors.len() == 1 {
            // Every slot is overwritten by the fill (cursors partition
            // the sequence); it is still zero-initialized first, as
            // `Vec::set_len` on uninitialized elements is UB.
            let mut alphas: Vec<u8> = vec![0; total];
            let ptr = alphas.as_mut_ptr() as usize;
            crate::pool::for_each(threads, (0..echunks.len()).collect(), |ci| {
                let mut cursor = cursors[ci].clone();
                for e in echunks[ci] {
                    each_cover(e, &mut |i, alpha| {
                        // SAFETY: chunk cursors write disjoint slots.
                        unsafe { *(ptr as *mut u8).add(cursor[i] as usize) = alpha };
                        cursor[i] += 1;
                    });
                }
            });
            renderer.agg.apply_label_band(rect, &offsets, &alphas, colors[0]);
        } else {
            // Zero-initialized first, as above.
            let mut packed: Vec<u64> = vec![0; total];
            let ptr = packed.as_mut_ptr() as usize;
            crate::pool::for_each(threads, (0..echunks.len()).collect(), |ci| {
                let mut cursor = cursors[ci].clone();
                for e in echunks[ci] {
                    let base = e.color.r as u64
                        | (e.color.g as u64) << 8
                        | (e.color.b as u64) << 16
                        | (e.color.a as u64) << 24;
                    each_cover(e, &mut |i, alpha| {
                        // SAFETY: chunk cursors write disjoint slots.
                        unsafe { *(ptr as *mut u64).add(cursor[i] as usize) = base | (alpha as u64) << 32 };
                        cursor[i] += 1;
                    });
                }
            });
            renderer.agg.apply_label_band_multi(rect, &offsets, &packed);
        }
        true
    }

    /// Draw the selected ticks with a plan from `plan_fast_ticks`.
    fn draw_fast_ticks(&self, plan: &FastPlan, renderer: &mut Renderer, ctx: &AxisCtx, clip: &ClipCtx) {
        // Batched gridline interior first: no mark or label reaches it,
        // and gridline order within it is preserved by the sequences.
        if let Some(interior) = plan.interior {
            let mut stamps: Vec<(&CoverStamp, i32)> = Vec::new();
            let mut grid_clip = (0, 0, renderer.agg.width as i32, renderer.agg.height as i32);
            for set in &plan.sets {
                if let GridMode::Fast(g) = &set.grid {
                    grid_clip = g.clip;
                    for k in 0..set.indices.len() {
                        if g.draw[k] {
                            stamps.push((&g.stamps[g.stamp_idx[k]], g.offsets[k]));
                        }
                    }
                }
            }
            let ok = if plan.vertical {
                renderer.agg.batch_vertical_stamps(&stamps, grid_clip, interior)
            } else {
                renderer.agg.batch_horizontal_stamps(&stamps, grid_clip, interior)
            };
            debug_assert!(ok);
            if !ok {
                // Patterns were verified constant in planning; if this
                // ever fails, fall back to per-tick stamps for the
                // interior as boundary (handled below by treating the
                // interior as not batched would double-draw, so instead
                // draw it per tick here).
                for set in &plan.sets {
                    if let GridMode::Fast(g) = &set.grid {
                        for k in 0..set.indices.len() {
                            if g.draw[k] {
                                let (dx, dy) = if plan.vertical { (g.offsets[k], 0) } else { (0, g.offsets[k]) };
                                let (rows, cols) = if plan.vertical {
                                    (Some(interior), None)
                                } else {
                                    (None, Some(interior))
                                };
                                renderer.agg.apply_cover_stamp(&g.stamps[g.stamp_idx[k]], dx, dy, g.clip, rows, cols);
                            }
                        }
                    }
                }
            }
        }
        // Mass tick labels overlap heavily in a thin band: when every
        // component is fast/skipped and the labels' pixel rectangle is
        // disjoint from the gridline and tick-mark rectangles (so moving
        // the labels after them changes no pixel), collect each band
        // pixel's blend sequence in draw order and fold it once
        // (`apply_label_band`) instead of blending every glyph span.
        if self.try_draw_label_band(plan, renderer, ctx, clip) {
            return;
        }
        for set in &plan.sets {
            let ticks = if set.major { self.major_ticks.as_deref() } else { self.minor_ticks.as_deref() };
            let Some(ticks) = ticks else { continue };
            for (k, &i) in set.indices.iter().enumerate() {
                let tick = &ticks[i];
                match &set.grid {
                    GridMode::Skip => {}
                    GridMode::Original => tick.gridline.lk().draw(renderer, ctx.trans, clip, None, false),
                    GridMode::Fast(g) => {
                        if g.draw[k] {
                            let (dx, dy) = if plan.vertical { (g.offsets[k], 0) } else { (0, g.offsets[k]) };
                            let stamp = &g.stamps[g.stamp_idx[k]];
                            match plan.interior {
                                None => renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, None, None),
                                Some(interior) => {
                                    if plan.vertical {
                                        renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, Some((i32::MIN, interior.0)), None);
                                        renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, Some((interior.1, i32::MAX)), None);
                                    } else {
                                        renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, None, Some((i32::MIN, interior.0)));
                                        renderer.agg.apply_cover_stamp(stamp, dx, dy, g.clip, None, Some((interior.1, i32::MAX)));
                                    }
                                }
                            }
                        }
                    }
                }
                for (mark, line) in [(&set.mark1, &tick.tick1line), (&set.mark2, &tick.tick2line)] {
                    match mark {
                        MarkMode::Skip => {}
                        MarkMode::Original => line.lk().draw(renderer, ctx.trans, clip, None, false),
                        MarkMode::Fast(m) => {
                            let (dx, dy) = m.points[k];
                            renderer.agg.stamp_marker(&m.stamp, dx, dy, m.cliprect);
                        }
                    }
                }
                for (label, text) in [(&set.label1, &tick.label1), (&set.label2, &tick.label2)] {
                    match label {
                        LabelMode::Skip => {}
                        LabelMode::Original => text.lk().draw(renderer, ctx.trans, clip),
                        LabelMode::Fast(l) => {
                            if let Some(t) = &l.templates[k] {
                                let (ax, ay) = l.anchors[k];
                                let x = t.line_xy.0 + ax;
                                let y = renderer.height - (t.line_xy.1 + ay);
                                renderer.draw_text_glyphs_and_boxes(&l.gc, x, y, 0.0, &t.fonts, &t.glyphs, &[]);
                            }
                        }
                    }
                }
            }
        }
    }
}
