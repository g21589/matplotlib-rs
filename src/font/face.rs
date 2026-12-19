//! `FT2Font` equivalent: a TrueType face with FreeType-compatible sizing,
//! transforms and rendering, and libraqm/HarfBuzz(hb-ft)-compatible layout.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::grays;
use super::outline::{div_fix, mul_div, mul_fix, BBox, FtMatrix, Outline};
use super::raster::OUTLINE_HIGH_PRECISION;
use super::sfnt::{FontError, SfntFace};
use super::tthint::{FaceHints, HintedSize};
use super::ttinterp::pix_round;

/// The `FT_LOAD_*` flags (matplotlib's `LoadFlags`) that glyph loading uses.
pub mod load_flags {
    pub const DEFAULT: u32 = 0;
    pub const NO_SCALE: u32 = 1 << 0;
    pub const NO_HINTING: u32 = 1 << 1;
    pub const NO_BITMAP: u32 = 1 << 3;
    pub const FORCE_AUTOHINT: u32 = 1 << 5;
    pub const IGNORE_TRANSFORM: u32 = 1 << 11;
    pub const NO_AUTOHINT: u32 = 1 << 15;
    pub const TARGET_LIGHT: u32 = 1 << 16;
    pub const TARGET_MONO: u32 = 2 << 16;

    /// `FT_LOAD_TARGET_MODE`
    pub fn target_mode(flags: u32) -> u8 {
        ((flags >> 16) & 15) as u8
    }

    /// matplotlib's `backend_agg.get_hinting_flag()` for a value of the
    /// `text.hinting` rcParam.
    pub fn from_rc(hinting: &str) -> u32 {
        match hinting {
            "default" | "either" => DEFAULT,
            "no_autohint" | "native" => NO_AUTOHINT,
            "force_autohint" | "auto" => FORCE_AUTOHINT,
            _ => NO_HINTING,
        }
    }
}
use load_flags::{FORCE_AUTOHINT, IGNORE_TRANSFORM, NO_AUTOHINT, NO_BITMAP, NO_HINTING, NO_SCALE};

/// A rendered glyph bitmap (`FT_Bitmap` + `bitmap_left/top`).
#[derive(Clone, Debug, Default)]
pub struct GlyphBitmap {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub rows: u32,
    /// Row-major coverage, row 0 is the top row.
    pub buffer: Vec<u8>,
}

/// A shaped glyph as returned by libraqm (`raqm_glyph_t`), 26.6 units.
#[derive(Clone, Copy, Debug)]
pub struct ShapedGlyph {
    pub index: u32,
    pub cluster: u32,
    pub x_advance: i32,
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
}

/// Glyph metrics in 26.6 (`linear_hori_advance` in 16.16).
#[derive(Clone, Copy, Debug, Default)]
pub struct GlyphMetrics {
    pub width: i64,
    pub height: i64,
    pub hori_bearing_x: i64,
    pub hori_bearing_y: i64,
    pub hori_advance: i64,
    pub linear_hori_advance: i64,
    pub bbox: BBox,
}

/// Size state (`FT_Size_Metrics`, unhinted root metrics).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SizeMetrics {
    pub x_ppem: u16,
    pub y_ppem: u16,
    pub x_scale: i64,
    pub y_scale: i64,
}

pub struct FontData {
    pub sfnt: SfntFace,
    pub hb_font: harfrust::Font,
    /// the `cmap` subtables (FreeType's charmaps) and the default one
    pub cmaps: Vec<super::cmap::Subtable>,
    pub default_cmap: Option<usize>,
    /// the TrueType hinting programs, read at the first hinted load
    hints: OnceLock<Option<FaceHints>>,
    /// the hinting state of each size and render mode hinted so far
    hinted_sizes: Mutex<HashMap<HintKey, Arc<HintedSize>>>,
}

/// What a size's hinting state depends on: the size metrics, the
/// resolution (`MPS`) and the render mode (`GETINFO`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HintKey {
    ppem: (u16, u16),
    scale: (i64, i64),
    resolution: u32,
    mode: u8,
}

/// An `FT2Font`-like object; cheap to create from shared [`FontData`].
#[derive(Clone)]
pub struct FtFont {
    pub data: Arc<FontData>,
    /// the selected charmap (`FT_Set_Charmap`)
    pub charmap: Option<usize>,
    pub size: SizeMetrics,
    pub matrix: FtMatrix,
    pub delta: (i64, i64),
    transform_flags: u32,
    /// Use embedded bitmap strikes as FreeType does (`FT2Font` objects): a
    /// size that rounds to a strike's ppem selects the strike, and glyphs
    /// with a bitmap in it load as bitmaps.  Off for drawing text, where
    /// matplotlib 3.11 loses such glyphs (it applies the glyph transform to
    /// outlines only) and the outlines are drawn instead.
    pub embedded_bitmaps: bool,
    /// the strike `set_size` selected
    strike: Option<super::sbit::Strike>,
    /// `FT_Set_Char_Size`'s resolution
    resolution: u32,
    /// the `FT_LOAD_*` flags of the loads that take none: laying out,
    /// measuring and rendering text (matplotlib passes its `text.hinting`
    /// flag for raster output)
    pub load_flags: u32,
}

impl FontData {
    pub fn from_bytes(bytes: Vec<u8>, index: u32) -> Result<FontData, FontError> {
        let hb_font = harfrust::Font::new(bytes.clone(), index)
            .ok_or_else(|| FontError("could not parse font for shaping".into()))?;
        let sfnt = SfntFace::parse(bytes, index)?;
        let cmaps = sfnt.table_data(b"cmap").map(super::cmap::subtables).unwrap_or_default();
        let default_cmap = super::cmap::default_charmap(&cmaps);
        Ok(FontData { sfnt, hb_font, cmaps, default_cmap, hints: OnceLock::new(), hinted_sizes: Mutex::default() })
    }

    /// The face's TrueType hinting programs (None: no TrueType outlines).
    fn face_hints(&self) -> Option<&FaceHints> {
        self.hints.get_or_init(|| FaceHints::new(&self.sfnt)).as_ref()
    }

    /// The hinting state of a size: `fpgm` and `prep` run once for each.
    fn hinted_size(&self, hints: &FaceHints, size: SizeMetrics, resolution: u32, mode: u8) -> Arc<HintedSize> {
        let key = HintKey { ppem: (size.x_ppem, size.y_ppem), scale: (size.x_scale, size.y_scale), resolution, mode };
        if let Some(h) = self.hinted_sizes.lock().unwrap().get(&key) {
            return h.clone();
        }
        let h = Arc::new(HintedSize::new(
            hints, &self.sfnt, size.x_ppem, size.y_ppem, size.x_scale, size.y_scale, resolution, mode,
        ));
        let mut sizes = self.hinted_sizes.lock().unwrap();
        if sizes.len() >= 64 {
            sizes.clear();
        }
        sizes.entry(key).or_insert(h).clone()
    }
}

struct HbFtFuncs<'a> {
    font: &'a FtFont,
}

impl<'a> harfrust::FontFuncs for HbFtFuncs<'a> {
    fn glyph_h_advance(&self, _font: &harfrust::ShaperFont, glyph: harfrust::GlyphId) -> i32 {
        self.font.hb_ft_advance(glyph.to_u32())
    }

    /// hb-ft: `FT_Get_Char_Index` on the selected charmap.
    fn nominal_glyph(&self, _font: &harfrust::ShaperFont, c: u32) -> Option<harfrust::GlyphId> {
        match self.font.glyph_index(c) {
            0 => None,
            g => Some(harfrust::GlyphId::new(g)),
        }
    }
}

impl FtFont {
    pub fn new(data: Arc<FontData>) -> Self {
        let charmap = data.default_cmap;
        FtFont {
            data,
            charmap,
            size: SizeMetrics::default(),
            matrix: FtMatrix::IDENTITY,
            delta: (0, 0),
            transform_flags: 0,
            embedded_bitmaps: false,
            strike: None,
            resolution: 72,
            load_flags: NO_HINTING,
        }
    }

    #[inline]
    pub fn sfnt(&self) -> &SfntFace {
        &self.data.sfnt
    }

    /// `FT2Font::set_size`: `FT_Set_Char_Size(ptsize * 64, 0, dpi, dpi)` and
    /// reset the transform to identity.
    pub fn set_size(&mut self, ptsize: f64, dpi: f64) {
        let mut char_width = (ptsize * 64.0) as i64;
        if char_width < 64 {
            char_width = 64;
        }
        let mut res = dpi as u32 as i64;
        if res == 0 {
            res = 72;
        }
        self.resolution = res as u32;
        let upem = self.sfnt().units_per_em as i64;
        // FT_REQUEST_WIDTH / FT_REQUEST_HEIGHT
        let scaled = (char_width * res + 36) / 72;
        let y_scale = div_fix(scaled, upem);
        let x_scale = div_fix(scaled, upem);
        let ppem = ((scaled + 32) >> 6) as u16;
        self.size = SizeMetrics { x_ppem: ppem, y_ppem: ppem, x_scale, y_scale };
        // tt_size_request / cff_size_request: a matching strike is selected
        // with its integer ppem (FT_Select_Metrics)
        self.strike = if self.embedded_bitmaps { super::sbit::match_size(self.sfnt(), scaled) } else { None };
        if let Some(s) = self.strike {
            let (x, y) = (s.x_ppem as i64, s.y_ppem as i64);
            self.size = SizeMetrics { x_ppem: x as u16, y_ppem: y as u16, x_scale: div_fix(x << 6, upem), y_scale: div_fix(y << 6, upem) };
        }
        self.set_transform(FtMatrix::IDENTITY, (0, 0));
    }

    /// `FT_Set_Transform`.
    pub fn set_transform(&mut self, matrix: FtMatrix, delta: (i64, i64)) {
        self.transform_flags = 0;
        self.matrix = matrix;
        if (matrix.xy | matrix.yx) != 0 || matrix.xx != 0x10000 || matrix.yy != 0x10000 {
            self.transform_flags |= 1;
        }
        self.delta = delta;
        if (delta.0 | delta.1) != 0 {
            self.transform_flags |= 2;
        }
    }

    /// `FT_Load_Glyph`'s choice for *flags*: the size's hinting state when
    /// the glyph is hinted by the TrueType bytecode interpreter, None when
    /// it loads unhinted — as here where FreeType would use its autohinter
    /// or its CFF hinter, which are not ported.
    fn native_hinting(&self, flags: u32) -> Option<Arc<HintedSize>> {
        if flags & (NO_HINTING | NO_SCALE) != 0 || self.size.x_ppem == 0 || self.size.y_ppem == 0 {
            return None;
        }
        let hints = self.data.face_hints()?;
        // the autohinter is chosen under transforms that keep the axes
        let m = &self.matrix;
        let axis_aligned = flags & IGNORE_TRANSFORM != 0 || (m.yx == 0 && m.xx != 0) || (m.xx == 0 && m.yx != 0);
        let mode = load_flags::target_mode(flags);
        let autohint = flags & FORCE_AUTOHINT != 0
            // (the TrueType driver does not hint lightly)
            || mode == super::ttinterp::MODE_LIGHT
            || !hints.native_by_default;
        if flags & NO_AUTOHINT == 0 && axis_aligned && autohint {
            return None;
        }
        Some(self.data.hinted_size(hints, self.size, self.resolution, mode))
    }

    /// Whether `FT_Load_Glyph(gid, flags)` hints with the TrueType bytecode
    /// interpreter.
    pub fn hints_natively(&self, flags: u32) -> bool {
        self.native_hinting(flags).is_some()
    }

    /// The face transform of a load, if any.
    fn transform_of(&self, flags: u32) -> Option<(&FtMatrix, (i64, i64))> {
        (self.transform_flags != 0 && flags & IGNORE_TRANSFORM == 0).then_some((&self.matrix, self.delta))
    }

    /// `FT_Load_Glyph(gid, flags)`'s outline, embedded bitmaps aside: scaled
    /// (or in font units with `FT_LOAD_NO_SCALE`), hinted as *flags* ask,
    /// with the face transform applied; and its `FT_OUTLINE_*` flags.
    pub fn load_outline(&self, gid: u32, flags: u32) -> Result<(Outline, u32), FontError> {
        let (mut o, mut oflags) = match self.native_hinting(flags) {
            Some(size) => {
                let g = size.load_glyph(self.sfnt(), gid)?;
                (g.outline.clone(), g.flags)
            }
            None if flags & NO_SCALE != 0 => (self.sfnt().load_glyph(gid, 0x10000, 0x10000)?, 0),
            None => (self.sfnt().load_glyph(gid, self.size.x_scale, self.size.y_scale)?, 0),
        };
        // the TrueType and CFF loaders ask for high precision below 24 ppem
        if flags & NO_SCALE == 0 && self.size.y_ppem < 24 {
            oflags |= OUTLINE_HIGH_PRECISION;
        }
        if let Some((m, d)) = self.transform_of(flags) {
            // ft_smooth_transform applies both unconditionally
            o.transform(m);
            o.translate(d.0, d.1);
        }
        Ok((o, oflags))
    }

    /// `FT_Load_Glyph(NO_HINTING)`: scaled outline with the face transform applied.
    pub fn load_glyph(&self, gid: u32) -> Result<Outline, FontError> {
        Ok(self.load_outline(gid, NO_HINTING)?.0)
    }

    /// `FT_Load_Glyph(load_flags)` + `FT_Render_Glyph(FT_RENDER_MODE_NORMAL)`.
    pub fn render_glyph(&self, gid: u32) -> Result<GlyphBitmap, FontError> {
        let (mut outline, _) = self.load_outline(gid, self.load_flags)?;
        render_outline(&mut outline, Some(self.size))
    }

    /// `FT_Load_Glyph(load_flags)` + `FT_Render_Glyph(FT_RENDER_MODE_MONO)`,
    /// as 0 or 255 (see [`render_outline_mono`]).
    pub fn render_glyph_mono(&self, gid: u32) -> Result<GlyphBitmap, FontError> {
        let (mut outline, flags) = self.load_outline(gid, self.load_flags)?;
        render_outline_mono(&mut outline, flags, Some(self.size))
    }

    /// Metrics of `FT_Load_Glyph(gid, FT_LOAD_NO_HINTING)` as matplotlib's
    /// `FT2Font.load_glyph` reports them (26.6, `linearHoriAdvance` 16.16).
    pub fn glyph_metrics(&self, gid: u32) -> Result<GlyphMetrics, FontError> {
        Ok(self.load_glyph_full(gid, NO_HINTING)?.1)
    }

    /// `FT_Load_Glyph(gid, flags)`: the outline (after the face transform)
    /// and its metrics; with `FT_LOAD_NO_SCALE`, in font units.
    pub fn load_glyph_full(&self, gid: u32, flags: u32) -> Result<(Outline, GlyphMetrics), FontError> {
        let no_scale = flags & NO_SCALE != 0;
        // (FT_LOAD_NO_SCALE implies FT_LOAD_NO_BITMAP)
        if let (Some(strike), false) = (self.strike, no_scale || flags & NO_BITMAP != 0) {
            if let Some(m) = super::sbit::glyph_metrics(self.sfnt(), &strike, gid) {
                let bbox = bitmap_cbox(&m);
                // load_sbit_image; linearHoriAdvance still from `hmtx`, and the
                // bbox is the bitmap's (ft_bitmap_glyph_bbox)
                let (_, aw) = self.sfnt().hmetrics(gid);
                let (left, top) = (m.hori_bearing_x as i64 * 64, m.hori_bearing_y as i64 * 64);
                let (width, height) = (m.width as i64 * 64, m.height as i64 * 64);
                let metrics = GlyphMetrics {
                    width,
                    height,
                    hori_bearing_x: left,
                    hori_bearing_y: top,
                    hori_advance: m.hori_advance as i64 * 64,
                    linear_hori_advance: super::outline::mul_div(aw as i64, self.size.x_scale, 64),
                    bbox,
                };
                return Ok((Outline::default(), metrics));
            }
        }
        let (mut o, mut m) = match self.native_hinting(flags) {
            Some(size) => {
                let g = size.load_glyph(self.sfnt(), gid)?;
                // ft_glyphslot_grid_fit_metrics
                let cb = g.cbox;
                let (right, bottom) = ((cb.x_max + 63) & !63, cb.y_min & !63);
                let (left, top) = (cb.x_min & !63, (cb.y_max + 63) & !63);
                let m = GlyphMetrics {
                    width: right - left,
                    height: top - bottom,
                    hori_bearing_x: left,
                    hori_bearing_y: top,
                    hori_advance: pix_round(g.advance),
                    linear_hori_advance: mul_div(g.linear, self.size.x_scale, 64),
                    bbox: BBox::default(),
                };
                (g.outline.clone(), m)
            }
            None => {
                let (xs, ys) = if no_scale { (0x10000, 0x10000) } else { (self.size.x_scale, self.size.y_scale) };
                let (o, advance) = self.sfnt().load_glyph_advance(gid, xs, ys)?;
                let cb = o.cbox();
                let (_, aw) = self.sfnt().hmetrics(gid);
                let m = GlyphMetrics {
                    width: cb.x_max - cb.x_min,
                    height: cb.y_max - cb.y_min,
                    hori_bearing_x: cb.x_min,
                    hori_bearing_y: cb.y_max,
                    hori_advance: advance,
                    linear_hori_advance: mul_div(aw as i64, self.size.x_scale, 64),
                    bbox: BBox::default(),
                };
                (o, m)
            }
        };
        if let Some((mat, d)) = self.transform_of(flags) {
            o.transform(mat);
            o.translate(d.0, d.1);
        }
        m.bbox = o.cbox();
        Ok((o, m))
    }

    /// The bitmap metrics of `gid` in the selected strike (None: an outline
    /// glyph).
    pub fn bitmap_metrics(&self, gid: u32) -> Option<super::sbit::SbitMetrics> {
        super::sbit::glyph_metrics(self.sfnt(), self.strike.as_ref()?, gid)
    }

    /// `FT_Get_Kerning` (mode 0 default, 1 unfitted, 2 unscaled), 26.6.
    pub fn kerning(&self, left: u32, right: u32, mode: u32) -> i64 {
        let k = self.sfnt().kerning(left, right) as i64;
        if mode == 2 {
            return k;
        }
        let mut x = mul_fix(k, self.size.x_scale);
        if mode == 0 {
            if self.size.x_ppem < 25 {
                x = super::outline::mul_div(x, self.size.x_ppem as i64, 25);
            }
            x = (x + 32) & !63;
        }
        x
    }

    /// `FT_Get_Advance(face, gid, FT_LOAD_NO_HINTING)`, 16.16.
    pub fn advance_16_16(&self, gid: u32) -> i64 {
        let (_, aw) = self.sfnt().hmetrics(gid);
        mul_fix(1024 * aw as i64, self.size.x_scale)
    }

    /// `hb_ft_get_glyph_h_advances` (26.6) with `load_flags`.
    pub fn hb_ft_advance(&self, gid: u32) -> i32 {
        let v = match self.native_hinting(self.load_flags) {
            // FT_Get_Advance: a full load (FT_LOAD_ADVANCE_ONLY uses only
            // `hdmx` widths, which v40 ignores), its grid-fitted advance
            // transformed (FT_Vector_Transform)
            Some(size) => match size.load_glyph(self.sfnt(), gid) {
                Ok(g) => {
                    let adv = pix_round(g.advance);
                    1024 * self.transform_of(self.load_flags).map_or(adv, |(m, _)| mul_fix(adv, m.xx))
                }
                Err(_) => 0,
            },
            None => self.advance_16_16(gid),
        }
        .abs();
        let x_mult: f32 = 1.0;
        ((v as f32 * x_mult + (1 << 9) as f32) as i32) >> 10
    }

    /// The control box of `FT_Load_Glyph(gid, load_flags)`'s outline,
    /// embedded bitmaps aside (None: an empty outline).
    pub fn outline_cbox(&self, gid: u32) -> Result<Option<BBox>, FontError> {
        let (o, _) = self.load_outline(gid, self.load_flags)?;
        Ok((!o.points.is_empty()).then(|| o.cbox()))
    }

    /// hb-ft font scale (26.6 per em).
    pub fn hb_scale(&self) -> (i32, i32) {
        let upem = self.sfnt().units_per_em as u64;
        let xs = ((self.size.x_scale as u64 * upem + (1 << 15)) >> 16) as i32;
        let ys = ((self.size.y_scale as u64 * upem + (1 << 15)) >> 16) as i32;
        (xs, ys)
    }

    /// `FT_Get_Char_Index`.
    pub fn glyph_index(&self, c: u32) -> u32 {
        let Some(i) = self.charmap else { return 0 };
        let Some(cmap) = self.sfnt().table_data(b"cmap") else { return 0 };
        let g = super::cmap::char_index(cmap, &self.data.cmaps[i], c);
        if g >= self.sfnt().num_glyphs as u32 {
            0
        } else {
            g
        }
    }

    /// libraqm layout of `text` (LTR, single font): glyph ids and 26.6 positions.
    pub fn shape(&self, text: &[u32]) -> Vec<ShapedGlyph> {
        shape_with(&[self], text, &vec![0; text.len()]).into_iter().map(|(_, g)| g).collect()
    }

    /// `FT2Font::set_text` with angle 0: returns (advance, bbox) in 26.6.
    pub fn set_text(&self, text: &[u32]) -> (i64, BBox) {
        let glyphs = self.shape(text);
        let mut bbox = BBox { x_min: 32000, y_min: 32000, x_max: -32000, y_max: -32000 };
        let mut pen = (0i64, 0i64);
        for g in &glyphs {
            if g.index == 0 {
                continue;
            }
            let gb = match self.bitmap_metrics(g.index) {
                Some(m) => {
                    pen.0 += g.x_offset as i64;
                    pen.1 += g.y_offset as i64;
                    bitmap_cbox(&m)
                }
                None => {
                    let Ok(cb) = self.outline_cbox(g.index) else {
                        continue;
                    };
                    pen.0 += g.x_offset as i64;
                    pen.1 += g.y_offset as i64;
                    cb.map_or_else(BBox::default, |b| BBox {
                        x_min: b.x_min + pen.0, x_max: b.x_max + pen.0,
                        y_min: b.y_min + pen.1, y_max: b.y_max + pen.1,
                    })
                }
            };
            bbox.x_min = bbox.x_min.min(gb.x_min);
            bbox.x_max = bbox.x_max.max(gb.x_max);
            bbox.y_min = bbox.y_min.min(gb.y_min);
            bbox.y_max = bbox.y_max.max(gb.y_max);
            pen.0 += (g.x_advance - g.x_offset) as i64;
            pen.1 += (g.y_advance - g.y_offset) as i64;
        }
        if bbox.x_min > bbox.x_max {
            bbox = BBox::default();
        }
        (pen.0, bbox)
    }

    /// matplotlib's `RendererAgg.get_text_width_height_descent` for plain text.
    pub fn text_width_height_descent(&self, text: &[u32]) -> (f64, f64, f64) {
        let (adv, bbox) = self.set_text(text);
        (adv as f64 / 64.0, (bbox.y_max - bbox.y_min) as f64 / 64.0, (-bbox.y_min) as f64 / 64.0)
    }

    /// `FT2Font._layout`: (glyph index, x, y) in pixels for each glyph.
    pub fn layout(&self, text: &[u32]) -> Vec<(u32, f64, f64)> {
        let glyphs = self.shape(text);
        let mut items = Vec::with_capacity(glyphs.len());
        let (mut x, mut y) = (0i64, 0i64);
        for g in &glyphs {
            items.push((g.index, (x + g.x_offset as i64) as f64 / 64.0, (y + g.y_offset as i64) as f64 / 64.0));
            x += g.x_advance as i64;
            y += g.y_advance as i64;
        }
        items
    }
}

/// libraqm's layout of `text` where character `i` uses `fonts[face_of[i]]`:
/// runs split by script and by font, each shaped with the whole text as
/// context (LTR).  Returns (font, glyph) pairs.
pub fn shape_with(fonts: &[&FtFont], text: &[u32], face_of: &[usize]) -> Vec<(usize, ShapedGlyph)> {
    if text.is_empty() {
        return Vec::new();
    }
    let funcs: Vec<HbFtFuncs> = fonts.iter().map(|f| HbFtFuncs { font: f }).collect();
    let shapers: Vec<harfrust::ShaperFont> = fonts
        .iter()
        .zip(funcs.iter())
        .map(|(f, funcs)| {
            let (xs, ys) = f.hb_scale();
            harfrust::ShaperFont::new(&f.data.hb_font).with_scale_separate(xs, ys).with_font_funcs(Some(funcs))
        })
        .collect();
    let mut out = Vec::with_capacity(text.len());
    for (sstart, send, script) in resolve_script_runs(text) {
        let mut start = sstart;
        while start < send {
            let face = face_of[start];
            let mut end = start + 1;
            while end < send && face_of[end] == face {
                end += 1;
            }
            let mut buffer = harfrust::Buffer::new();
            // raqm adds the full text, shaping only the run (context is kept).
            buffer.set_pre_context_codepoints(&text[..start]);
            for (i, &c) in text.iter().enumerate().take(end).skip(start) {
                buffer.push(c, i as u32);
            }
            buffer.set_post_context_codepoints(&text[end..]);
            buffer.set_direction(harfrust::Direction::LeftToRight);
            buffer.set_script(Some(script));
            buffer.set_flags(harfrust::BufferFlags::BEGINNING_OF_TEXT | harfrust::BufferFlags::END_OF_TEXT);
            if harfrust::shape(&shapers[face], &mut buffer, harfrust::ShapeOptions::new()).is_ok() {
                for (info, pos) in buffer.glyph_infos().iter().zip(buffer.glyph_positions().iter()) {
                    out.push((
                        face,
                        ShapedGlyph {
                            index: info.glyph_id,
                            cluster: info.cluster,
                            x_advance: pos.x_advance,
                            y_advance: pos.y_advance,
                            x_offset: pos.x_offset,
                            y_offset: pos.y_offset,
                        },
                    ));
                }
            }
            start = end;
        }
    }
    out
}

/// `FT2Font::layout` with a fallback list (`fonts[1..]`): clusters with a
/// missing glyph go to the next fallback, and the text is laid out again,
/// until nothing is missing or the fallbacks run out.
pub fn layout_with_fallbacks(fonts: &[&FtFont], text: &[u32]) -> Vec<(usize, ShapedGlyph)> {
    layout_with_fallbacks_used(fonts, text).0
}

/// [`layout_with_fallbacks`] and the fallbacks that were used.
pub fn layout_with_fallbacks_used(fonts: &[&FtFont], text: &[u32]) -> (Vec<(usize, ShapedGlyph)>, Vec<usize>) {
    let mut used_fallbacks = Vec::new();
    let mut face_of = vec![0usize; text.len()];
    let mut glyphs = shape_with(fonts, text, &face_of);
    for fb in 1..fonts.len() {
        if glyphs.iter().all(|(_, g)| g.index != 0) {
            break;
        }
        let mut clusters: std::collections::BTreeMap<u32, bool> = std::collections::BTreeMap::new();
        for (_, g) in &glyphs {
            *clusters.entry(g.cluster).or_insert(false) |= g.index == 0;
        }
        let keys: Vec<(u32, bool)> = clusters.into_iter().collect();
        let mut used = false;
        for (k, &(cluster, missing)) in keys.iter().enumerate() {
            if missing {
                let next = keys.get(k + 1).map(|c| c.0 as usize).unwrap_or(text.len());
                for f in face_of.iter_mut().take(next).skip(cluster as usize) {
                    *f = fb;
                }
                used = true;
            }
        }
        if !used {
            break;
        }
        used_fallbacks.push(fb);
        glyphs = shape_with(fonts, text, &face_of);
    }
    (glyphs, used_fallbacks)
}

/// `ft_bitmap_glyph_bbox` of a bitmap glyph, which stays where it is:
/// `FT_Glyph_Transform` cannot move bitmaps (matplotlib's `set_text`
/// ignores that error).
fn bitmap_cbox(m: &super::sbit::SbitMetrics) -> BBox {
    let (left, top) = (m.hori_bearing_x as i64 * 64, m.hori_bearing_y as i64 * 64);
    BBox { x_min: left, y_min: top - m.height as i64 * 64, x_max: left + m.width as i64 * 64, y_max: top }
}

/// `FT2Font::set_text` with fallbacks and angle 0: (advance, bbox) in 26.6,
/// the characters of missing glyphs or glyphs from fonts flagged as last
/// resort (`warn[font]`), and the fonts named in the warning (matplotlib's
/// `glyph_seen_fonts`: the used fallbacks, then the primary font).
pub fn set_text_with_fallbacks(fonts: &[&FtFont], text: &[u32], warn: &[bool]) -> (i64, BBox, Vec<u32>, Vec<usize>) {
    let (glyphs, used) = layout_with_fallbacks_used(fonts, text);
    measure_layout(fonts, text, warn, &glyphs, used, &mut Default::default())
}

/// Control boxes for one set of sized fonts. Empty outlines have a
/// position-independent zero box, including when the pen has advanced.
pub(crate) type GlyphBounds = std::collections::HashMap<(usize, u32), Option<BBox>>;

pub(crate) fn measure_layout(
    fonts: &[&FtFont],
    text: &[u32],
    warn: &[bool],
    glyphs: &[(usize, ShapedGlyph)],
    used: Vec<usize>,
    bounds: &mut GlyphBounds,
) -> (i64, BBox, Vec<u32>, Vec<usize>) {
    let mut seen: Vec<usize> = used.into_iter().filter(|&f| !warn.get(f).copied().unwrap_or(false)).collect();
    seen.push(0);
    let mut bbox = BBox { x_min: 32000, y_min: 32000, x_max: -32000, y_max: -32000 };
    let mut pen = (0i64, 0i64);
    let mut missing = Vec::new();
    for (f, g) in glyphs {
        if g.index == 0 {
            missing.push(text[g.cluster as usize]);
            continue;
        }
        if warn.get(*f).copied().unwrap_or(false) {
            missing.push(text[g.cluster as usize]);
        }
        let gb = match fonts[*f].bitmap_metrics(g.index) {
            Some(m) => {
                pen.0 += g.x_offset as i64;
                pen.1 += g.y_offset as i64;
                bitmap_cbox(&m)
            }
            None => {
                let gb = match bounds.entry((*f, g.index)) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let Ok(cb) = fonts[*f].outline_cbox(g.index) else { continue };
                        *e.insert(cb)
                    }
                };
                pen.0 += g.x_offset as i64;
                pen.1 += g.y_offset as i64;
                gb.map_or_else(BBox::default, |b| BBox {
                    x_min: b.x_min + pen.0, x_max: b.x_max + pen.0,
                    y_min: b.y_min + pen.1, y_max: b.y_max + pen.1,
                })
            }
        };
        bbox.x_min = bbox.x_min.min(gb.x_min);
        bbox.x_max = bbox.x_max.max(gb.x_max);
        bbox.y_min = bbox.y_min.min(gb.y_min);
        bbox.y_max = bbox.y_max.max(gb.y_max);
        pen.0 += (g.x_advance - g.x_offset) as i64;
        pen.1 += (g.y_advance - g.y_offset) as i64;
    }
    if bbox.x_min > bbox.x_max {
        bbox = BBox::default();
    }
    (pen.0, bbox, missing, seen)
}

/// `FT2Font._layout` with fallbacks: (font, glyph index, x, y) in pixels.
pub fn layout_items_with_fallbacks(fonts: &[&FtFont], text: &[u32]) -> Vec<(usize, u32, f64, f64)> {
    positioned_glyphs(&layout_with_fallbacks(fonts, text)).collect()
}

pub(crate) fn positioned_glyphs(glyphs: &[(usize, ShapedGlyph)]) -> impl Iterator<Item = (usize, u32, f64, f64)> + '_ {
    let (mut x, mut y) = (0i64, 0i64);
    glyphs.iter().map(move |(f, g)| {
        let item = (*f, g.index, (x + g.x_offset as i64) as f64 / 64.0, (y + g.y_offset as i64) as f64 / 64.0);
        x += g.x_advance as i64;
        y += g.y_advance as i64;
        item
    })
}

/// `ft_glyphslot_preset_bitmap` + `ft_smooth_render` for NORMAL mode.
pub fn render_outline(outline: &mut Outline, size: Option<SizeMetrics>) -> Result<GlyphBitmap, FontError> {
    let cbox = outline.cbox();
    // rough estimate of pixel box
    let mut pbox = BBox { x_min: cbox.x_min >> 6, y_min: cbox.y_min >> 6, x_max: cbox.x_max >> 6, y_max: cbox.y_max >> 6 };
    // tiny remainder box
    let rem = BBox { x_min: cbox.x_min & 63, y_min: cbox.y_min & 63, x_max: cbox.x_max & 63, y_max: cbox.y_max & 63 };
    pbox.x_min += rem.x_min >> 6;
    pbox.y_min += rem.y_min >> 6;
    pbox.x_max += (rem.x_max + 63) >> 6;
    pbox.y_max += (rem.y_max + 63) >> 6;

    let x_left = pbox.x_min;
    let y_top = pbox.y_max;
    let width = pbox.x_max - pbox.x_min;
    let height = pbox.y_max - pbox.y_min;

    let too_big = width >= 0x10000
        || height >= 0x10000
        || pbox.x_min < -0x1000000
        || pbox.x_max >= 0x1000000
        || pbox.y_min < -0x1000000
        || pbox.y_max >= 0x1000000
        || size.map(|s| width > 10 * s.x_ppem as i64 || height > 10 * s.y_ppem as i64).unwrap_or(false);
    if too_big {
        return Err(FontError("Raster_Overflow".into()));
    }

    let mut bm = GlyphBitmap { left: x_left as i32, top: y_top as i32, width: width as u32, rows: height as u32, buffer: Vec::new() };
    if bm.rows == 0 || bm.width == 0 {
        return Ok(bm);
    }
    bm.buffer = vec![0u8; (bm.rows * bm.width) as usize];

    let x_shift = 64 * -(bm.left as i64);
    let y_shift = 64 * -(bm.top as i64) + 64 * bm.rows as i64;
    outline.translate(x_shift, y_shift);

    if outline.overlap {
        // ft_smooth_raster_overlap: 4x oversampling with averaged spans
        const SCALE: i64 = 4;
        if (bm.width as i64) * SCALE > 0x7FFF {
            return Err(FontError("Raster_Overflow".into()));
        }
        let mut inflated = outline.clone();
        for p in &mut inflated.points {
            p.0 *= SCALE;
            p.1 *= SCALE;
        }
        let pitch = bm.width as usize;
        let rows = bm.rows as usize;
        let buf = &mut bm.buffer;
        grays::render_direct(&inflated, (bm.width as i64 * SCALE) as i32, (bm.rows as i64 * SCALE) as i32, |y, spans| {
            let row = rows - 1 - (y as usize / SCALE as usize);
            let dst = &mut buf[row * pitch..(row + 1) * pitch];
            for sp in spans {
                let cover = (sp.coverage as u32 + (SCALE * SCALE / 2) as u32) / (SCALE * SCALE) as u32;
                for x in 0..sp.len as usize {
                    let idx = (sp.x as usize + x) / SCALE as usize;
                    let sum = dst[idx] as u32 + cover;
                    dst[idx] = (sum - (sum >> 8)) as u8;
                }
            }
        });
    } else {
        grays::render_to_bitmap(outline, bm.width, bm.rows, &mut bm.buffer);
    }
    outline.translate(-x_shift, -y_shift);
    Ok(bm)
}

/// `ft_glyphslot_preset_bitmap` + `ft_raster1_render` for MONO mode (the
/// outline's *flags*, `FT_OUTLINE_*`, choose the precision and drop-out
/// control), with the bitmap converted to 8 bits as matplotlib's Agg
/// backend uses it: 0 or 255 (`FT_Bitmap_Convert`, then times 0xff).
pub fn render_outline_mono(outline: &mut Outline, flags: u32, size: Option<SizeMetrics>) -> Result<GlyphBitmap, FontError> {
    let (x_left, y_top, width, height) = super::raster::mono_pixel_box(outline.cbox());
    let too_big = width >= 0x10000
        || height >= 0x10000
        || x_left < -0x1000000
        || x_left + width >= 0x1000000
        || y_top - height < -0x1000000
        || y_top >= 0x1000000
        || size.map(|s| width > 10 * s.x_ppem as i64 || height > 10 * s.y_ppem as i64).unwrap_or(false);
    if too_big {
        return Err(FontError("Raster_Overflow".into()));
    }
    let mut bm = GlyphBitmap { left: x_left as i32, top: y_top as i32, width: width as u32, rows: height as u32, buffer: Vec::new() };
    if bm.rows == 0 || bm.width == 0 {
        return Ok(bm);
    }
    let pitch = (((width + 15) >> 4) << 1) as usize;
    let mut bits = vec![0u8; pitch * bm.rows as usize];
    let x_shift = -64 * x_left;
    let y_shift = 64 * (height - y_top);
    outline.translate(x_shift, y_shift);
    let res = super::raster::render(outline, flags, &mut bits, bm.width, bm.rows, pitch);
    outline.translate(-x_shift, -y_shift);
    res.map_err(|e| FontError(format!("{e:?}")))?;
    let w = bm.width as usize;
    bm.buffer = Vec::with_capacity(w * bm.rows as usize);
    for row in bits.chunks_exact(pitch) {
        bm.buffer.extend((0..w).map(|x| if row[x >> 3] & (0x80 >> (x & 7)) != 0 { 255 } else { 0 }));
    }
    Ok(bm)
}

const PAIRED_CHARS: [u32; 34] = [
    0x0028, 0x0029, 0x003c, 0x003e, 0x005b, 0x005d, 0x007b, 0x007d, 0x00ab, 0x00bb, 0x2018, 0x2019, 0x201c, 0x201d,
    0x2039, 0x203a, 0x3008, 0x3009, 0x300a, 0x300b, 0x300c, 0x300d, 0x300e, 0x300f, 0x3010, 0x3011, 0x3014, 0x3015,
    0x3016, 0x3017, 0x3018, 0x3019, 0x301a, 0x301b,
];

fn pair_index(c: u32) -> i32 {
    match PAIRED_CHARS.binary_search(&c) {
        Ok(i) => i as i32,
        Err(_) => -1,
    }
}

/// libraqm's `_raqm_resolve_scripts` followed by splitting into script runs.
pub fn resolve_script_runs(text: &[u32]) -> Vec<(usize, usize, harfrust::Script)> {
    use harfrust::Script;
    let n = text.len();
    let mut scripts: Vec<Script> = text.iter().map(|&c| harfrust::unicode::script(c)).collect();
    let mut last_script_index: i32 = -1;
    let mut last_set_index: i32 = -1;
    let mut last_script = Script::UNKNOWN;
    // 1-based stack of (script, pair index)
    let mut stack: Vec<(Script, i32)> = Vec::new();
    for i in 0..n {
        if scripts[i] == Script::COMMON && last_script_index != -1 {
            let pi = pair_index(text[i]);
            if pi >= 0 {
                if pi & 1 == 0 {
                    scripts[i] = last_script;
                    last_set_index = i as i32;
                    stack.push((scripts[i], pi));
                } else {
                    while let Some(&(_, top_pi)) = stack.last() {
                        if top_pi == (pi & !1) {
                            break;
                        }
                        stack.pop();
                    }
                    if let Some(&(s, _)) = stack.last() {
                        scripts[i] = s;
                        last_script = s;
                        last_set_index = i as i32;
                    } else {
                        scripts[i] = last_script;
                        last_set_index = i as i32;
                    }
                }
            } else {
                scripts[i] = last_script;
                last_set_index = i as i32;
            }
        } else if scripts[i] == Script::INHERITED && last_script_index != -1 {
            scripts[i] = last_script;
            last_set_index = i as i32;
        } else {
            for j in (last_set_index + 1) as usize..i {
                scripts[j] = scripts[i];
            }
            last_script = scripts[i];
            last_script_index = i as i32;
            last_set_index = i as i32;
        }
    }
    if n >= 2 {
        for i in (0..n - 1).rev() {
            if scripts[i] == Script::INHERITED || scripts[i] == Script::COMMON {
                scripts[i] = scripts[i + 1];
            }
        }
    }
    let mut runs = Vec::new();
    let mut start = 0;
    for i in 1..=n {
        if i == n || scripts[i] != scripts[start] {
            runs.push((start, i, scripts[start]));
            start = i;
        }
    }
    runs
}
