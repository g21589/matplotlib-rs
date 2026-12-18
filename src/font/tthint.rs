//! FreeType 2.14.3's hinted TrueType glyph loading (`src/truetype/ttgload.c`
//! and the size setup of `ttobjs.c`, with the bytecode interpreter of
//! [`super::ttinterp`]), as matplotlib's `LoadFlags.DEFAULT` gets it for
//! fonts that FreeType hints natively: interpreter version 40, square
//! pixels, the default instance and no `hdmx` widths.
//!
//! FreeType keeps one execution context per size, so a glyph program that
//! changes the size's state (the twilight zone, `WCVTF`, or the graphics
//! state reset of `INSTCTRL` selector 2) can change later loads until the
//! size is set again.  Here each load starts from the state `prep` left,
//! as FreeType's does after `FT_Set_Char_Size` (which matplotlib calls
//! before rendering each glyph of a text).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::outline::{div_fix, mul_div, mul_fix, BBox, Outline};
use super::raster::{OUTLINE_IGNORE_DROPOUTS, OUTLINE_INCLUDE_STUBS, OUTLINE_SMART_DROPOUTS};
use super::sfnt::{FontError, GlyphHeader, SfntFace, OVERLAP_COMPOUND, USE_MY_METRICS};
use super::ttinterp::{
    pix_round, Error, Exec, MaxProfile, Metrics, TtMetrics, Vector, Zone, DEFAULT_GS, MODE_LCD, MODE_LCD_V,
    MODE_MONO, MODE_NORMAL, RANGE_CVT, RANGE_FONT, RANGE_GLYPH, TAG_HAS_SCANMODE, TAG_TOUCH_BOTH,
};

/// `ROUND_XY_TO_GRID`
const ROUND_XY_TO_GRID: u16 = 0x0004;
/// `WE_HAVE_INSTR`
const WE_HAVE_INSTR: u16 = 0x0100;

/// The hinting programs and tables of a face.
pub struct FaceHints {
    fpgm: Option<Arc<[u8]>>,
    prep: Option<Arc<[u8]>>,
    /// the unscaled CVT
    cvt: Vec<i16>,
    maxp: MaxProfile,
    /// whether `FT_LOAD_DEFAULT` uses these (else FreeType's autohinter)
    pub native_by_default: bool,
}

impl FaceHints {
    /// None unless the face has TrueType outlines (FreeType's CFF hinter is
    /// not ported).
    pub fn new(sfnt: &SfntFace) -> Option<FaceHints> {
        if !sfnt.has_glyph_locations() {
            return None;
        }
        let program = |tag: &[u8; 4]| -> Option<Arc<[u8]>> { sfnt.table_data(tag).filter(|t| !t.is_empty()).map(Arc::from) };
        let fpgm = program(b"fpgm");
        let prep = program(b"prep");
        let cvt = sfnt
            .table_data(b"cvt ")
            .map(|t| t.chunks_exact(2).map(|c| i16::from_be_bytes([c[0], c[1]])).collect())
            .unwrap_or_default();
        // tt_face_load_maxp
        let mut maxp = MaxProfile::default();
        if let Some(t) = sfnt.table_data(b"maxp") {
            let u16_at = |o: usize| u16::from_be_bytes([t[o], t[o + 1]]);
            if t.len() >= 32 && u32::from_be_bytes([t[0], t[1], t[2], t[3]]) >= 0x10000 {
                maxp.max_twilight_points = u16_at(16).min(0xFFFF - 4);
                maxp.max_storage = u16_at(18);
                maxp.max_function_defs = u16_at(20).max(64);
                maxp.max_instruction_defs = u16_at(22);
                maxp.max_stack_elements = u16_at(24);
            }
        }
        // FT_Load_Glyph autohints fonts without hinting programs
        let fpgm_len = fpgm.as_ref().map_or(0, |p: &Arc<[u8]>| p.len());
        let prep_len = prep.as_ref().map_or(0, |p: &Arc<[u8]>| p.len());
        let native_by_default = !(fpgm_len == 0 && prep_len <= 7);
        Some(FaceHints { fpgm, prep, cvt, maxp, native_by_default })
    }
}

/// A size's hinting state once `fpgm` and `prep` ran: what FreeType keeps
/// in a `TT_Size` and its execution context from one glyph to the next.
pub struct HintedSize {
    exec: Exec,
    /// the error of `fpgm` or `prep`, which makes every hinted load fail
    error: Option<Error>,
    /// the glyphs loaded so far (loads leave the state as `prep` left it)
    glyphs: Mutex<HashMap<u32, Arc<HintedGlyph>>>,
}

/// The most glyphs a size keeps.
const MAX_GLYPHS: usize = 4096;

/// A hinted glyph as `TT_Load_Glyph` leaves it, before `FT_Load_Glyph`
/// grid-fits the metrics.
#[derive(Clone, Debug, Default)]
pub struct HintedGlyph {
    /// the outline, moved so that its origin is at `pp1`
    pub outline: Outline,
    /// `FT_OUTLINE_*` dropout flags of the outline
    pub flags: u32,
    /// `metrics.horiAdvance` (26.6, not yet rounded)
    pub advance: i64,
    /// `linearHoriAdvance` before `FT_Load_Glyph` scales it (font units)
    pub linear: i64,
    /// the outline's control box
    pub cbox: BBox,
}

impl HintedSize {
    /// `FT_Set_Char_Size` (`tt_size_reset`, `tt_size_request`) and the first
    /// hinted load's `tt_size_init_bytecode` and `tt_size_run_prep`, from the
    /// root size metrics, for render mode *mode* (`FT_RENDER_MODE_*`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        face: &FaceHints,
        sfnt: &SfntFace,
        x_ppem: u16,
        y_ppem: u16,
        x_scale: i64,
        y_scale: i64,
        resolution: u32,
        mode: u8,
    ) -> HintedSize {
        let upem = sfnt.units_per_em as i64;
        let mut m = Metrics { x_ppem, y_ppem, x_scale, y_scale };
        if sfnt.head_flags & 8 != 0 {
            m.x_scale = div_fix((x_ppem as i64) << 6, upem);
            m.y_scale = div_fix((y_ppem as i64) << 6, upem);
        }
        let tt = if m.x_ppem >= m.y_ppem {
            TtMetrics { ppem: m.x_ppem as i64, scale: m.x_scale }
        } else {
            TtMetrics { ppem: m.y_ppem as i64, scale: m.y_scale }
        };
        let resolution = if resolution == 0 { 72 } else { resolution as i64 };
        let mut exec = Exec::new(&face.maxp, face.cvt.len(), sfnt.num_glyphs as u64);
        exec.size_metrics = m;
        exec.tt = tt;
        exec.point_size = mul_div(tt.ppem, 64 * 72, resolution);
        let mut size = HintedSize { exec, error: None, glyphs: Mutex::default() };
        if x_ppem < 1 || y_ppem < 1 {
            size.error = Some(Error::BadArgument);
            return size;
        }
        // (`fpgm` runs in the context's initial mode; `tt_loader_init` sets
        // the load's mode and runs `prep` again if it differs)
        size.exec.mode = MODE_NORMAL;
        size.error = size.run_fpgm(face).err();
        size.exec.mode = mode;
        size.error = size.error.or_else(|| size.run_prep(face).err());
        size
    }

    /// `tt_size_run_fpgm`
    fn run_fpgm(&mut self, face: &FaceHints) -> Result<(), Error> {
        let e = &mut self.exec;
        e.load_context();
        e.clear_code_range(RANGE_CVT);
        e.clear_code_range(RANGE_GLYPH);
        if let Some(fpgm) = &face.fpgm {
            e.set_code_range(RANGE_FONT, fpgm.clone());
            e.pts = Zone::default();
            e.run_context()?;
        }
        e.save_context();
        Ok(())
    }

    /// `tt_size_run_prep`
    fn run_prep(&mut self, face: &FaceHints) -> Result<(), Error> {
        let e = &mut self.exec;
        e.size_gs = DEFAULT_GS;
        for v in e.twilight.org.iter_mut().chain(e.twilight.cur.iter_mut()) {
            *v = Vector::default();
        }
        e.load_context();
        e.storage.iter_mut().for_each(|s| *s = 0);
        e.scale_cvt(&face.cvt);
        e.clear_code_range(RANGE_GLYPH);
        if let Some(prep) = &face.prep {
            e.set_code_range(RANGE_CVT, prep.clone());
            e.pts = Zone::default();
            e.run_context()?;
        }
        e.save_context();
        Ok(())
    }

    /// The hinted metrics (`size->hinted_metrics`).
    pub fn metrics(&self) -> Metrics {
        self.exec.size_metrics
    }

    /// `TT_Load_Glyph` with hinting, from this size's state (which it does
    /// not change).
    pub fn load_glyph(&self, sfnt: &SfntFace, gid: u32) -> Result<Arc<HintedGlyph>, FontError> {
        if let Some(g) = self.glyphs.lock().unwrap().get(&gid) {
            return Ok(g.clone());
        }
        let g = Arc::new(self.load_uncached(sfnt, gid)?);
        let mut glyphs = self.glyphs.lock().unwrap();
        if glyphs.len() >= MAX_GLYPHS {
            glyphs.clear();
        }
        Ok(glyphs.entry(gid).or_insert(g).clone())
    }

    fn load_uncached(&self, sfnt: &SfntFace, gid: u32) -> Result<HintedGlyph, FontError> {
        if let Some(e) = self.error {
            return Err(FontError(format!("hinting failed: {e:?}")));
        }
        if gid >= sfnt.num_glyphs as u32 {
            return Err(FontError("invalid glyph index".into()));
        }
        // tt_loader_init
        let mut exec = self.exec.clone();
        exec.backward_compatibility = 0;
        exec.load_context();
        let mut hinted = true;
        if exec.size_gs.instruct_control & 1 != 0 {
            hinted = false;
        }
        if exec.size_gs.instruct_control & 2 != 0 {
            exec.size_gs = DEFAULT_GS;
        }
        if exec.mode != MODE_MONO {
            exec.backward_compatibility = (exec.size_gs.instruct_control & 4) ^ 4;
        }
        let m = exec.size_metrics;
        let mut l = Loader {
            sfnt,
            exec,
            hinted,
            x_scale: m.x_scale,
            y_scale: m.y_scale,
            points: Vec::new(),
            tags: Vec::new(),
            contours: Vec::new(),
            pp: [Vector::default(); 4],
            linear: 0,
            linear_def: false,
            composites: Vec::new(),
            overlap: false,
        };
        l.load(gid, 0)?;
        // TT_Load_Glyph
        let mut outline = Outline {
            points: l.points.iter().map(|v| (v.x, v.y)).collect(),
            tags: l.tags,
            contours: l.contours,
            overlap: l.overlap,
            even_odd: false,
        };
        if l.pp[0].x != 0 {
            outline.translate(-l.pp[0].x, 0);
        }
        // the graphics state of the last program run: the glyph's, or `prep`
        let gs = l.exec.gs;
        let flags = if gs.scan_control {
            match gs.scan_type {
                0 => OUTLINE_INCLUDE_STUBS,
                1 => 0,
                4 => OUTLINE_SMART_DROPOUTS | OUTLINE_INCLUDE_STUBS,
                5 => OUTLINE_SMART_DROPOUTS,
                _ => OUTLINE_IGNORE_DROPOUTS,
            }
        } else {
            OUTLINE_IGNORE_DROPOUTS
        };
        let cbox = outline.cbox();
        Ok(HintedGlyph { outline, flags, advance: l.pp[1].x - l.pp[0].x, linear: l.linear, cbox })
    }
}

/// `TT_LoaderRec` with the glyph loader's base outline.
struct Loader<'a> {
    sfnt: &'a SfntFace,
    exec: Exec,
    hinted: bool,
    x_scale: i64,
    y_scale: i64,
    points: Vec<Vector>,
    tags: Vec<u8>,
    /// end points numbered in the whole outline
    contours: Vec<u16>,
    /// the phantom points pp1 to pp4
    pp: [Vector; 4],
    linear: i64,
    linear_def: bool,
    composites: Vec<u32>,
    overlap: bool,
}

impl Loader<'_> {
    /// `load_truetype_glyph`
    fn load(&mut self, gid: u32, recurse_count: u32) -> Result<(), FontError> {
        if recurse_count > 100 {
            return Err(FontError("invalid composite".into()));
        }
        if gid >= self.sfnt.num_glyphs as u32 {
            return Err(FontError("invalid glyph index".into()));
        }
        let h = self.sfnt.glyph_header(gid)?;
        // tt_get_metrics
        let (lsb, aw) = self.sfnt.hmetrics(gid);
        let (tsb, ah) = self.sfnt.vmetrics(gid, h.y_max);
        if !self.linear_def {
            self.linear_def = true;
            self.linear = aw as i64;
        }
        // tt_loader_set_pp (font units): v40 centres pp3 and pp4
        // horizontally, except for monochrome and LCD rendering
        let aw = aw as i64;
        let pp1 = Vector { x: h.x_min - lsb as i64, y: 0 };
        let pp3y = h.y_max + tsb;
        let cx = if matches!(self.exec.mode, MODE_MONO | MODE_LCD | MODE_LCD_V) { 0 } else { aw / 2 };
        self.pp = [
            pp1,
            Vector { x: pp1.x + aw, y: 0 },
            Vector { x: cx, y: pp3y },
            Vector { x: cx, y: pp3y - ah },
        ];
        if h.len == 0 || h.n_contours == 0 {
            self.scale_pp();
            return Ok(());
        }
        if h.n_contours > 0 {
            self.load_simple(&h)
        } else {
            self.load_composite(gid, &h, recurse_count)
        }
    }

    fn scale_pp(&mut self) {
        for p in &mut self.pp {
            p.x = mul_fix(p.x, self.x_scale);
            p.y = mul_fix(p.y, self.y_scale);
        }
    }

    /// `TT_Load_Simple_Glyph`, `TT_Process_Simple_Glyph` and adding the
    /// glyph to the outline.
    fn load_simple(&mut self, h: &GlyphHeader) -> Result<(), FontError> {
        let g = self.sfnt.read_simple_glyph(h)?;
        if g.overlap {
            self.overlap = true;
        }
        let n = g.points.len();
        // the points and phantom points in font units
        let mut cur: Vec<Vector> = g.points.iter().map(|&(x, y)| Vector { x, y }).collect();
        cur.extend_from_slice(&self.pp);
        let orus = if self.hinted { cur.clone() } else { Vec::new() };
        for v in &mut cur {
            v.x = mul_fix(v.x, self.x_scale);
            v.y = mul_fix(v.y, self.y_scale);
        }
        self.pp.copy_from_slice(&cur[n..]);
        let mut tags = g.tags;
        if self.hinted {
            tags.extend_from_slice(&[0; 4]);
            let mut zone = Zone {
                n_points: n + 4,
                org: Vec::new(),
                cur,
                orus,
                tags,
                contours: g.contours.clone(),
                first_point: 0,
            };
            let ins: Arc<[u8]> = Arc::from(&self.sfnt.data[g.instructions]);
            self.hint(&mut zone, ins, false);
            cur = zone.cur;
            tags = zone.tags;
            tags.truncate(n);
        }
        let base = self.points.len() as u16;
        self.points.extend_from_slice(&cur[..n]);
        self.tags.extend_from_slice(&tags);
        self.contours.extend(g.contours.iter().map(|c| c + base));
        Ok(())
    }

    /// `TT_Hint_Glyph`: the zone holds the points and the 4 phantom points.
    fn hint(&mut self, zone: &mut Zone, ins: Arc<[u8]>, is_composite: bool) {
        let n_ins = ins.len();
        if n_ins > 0 {
            zone.org = zone.cur.clone();
        }
        if is_composite {
            self.exec.metrics.x_scale = 0x10000;
            self.exec.metrics.y_scale = 0x10000;
            zone.orus = zone.cur.clone();
        } else {
            self.exec.metrics.x_scale = self.exec.size_metrics.x_scale;
            self.exec.metrics.y_scale = self.exec.size_metrics.y_scale;
        }
        let n = zone.n_points;
        zone.cur[n - 4].x = pix_round(zone.cur[n - 4].x);
        zone.cur[n - 3].x = pix_round(zone.cur[n - 3].x);
        zone.cur[n - 2].y = pix_round(zone.cur[n - 2].y);
        zone.cur[n - 1].y = pix_round(zone.cur[n - 1].y);
        if n_ins > 0 {
            self.exec.set_code_range(RANGE_GLYPH, ins);
            self.exec.is_composite = is_composite;
            self.exec.pts = std::mem::take(zone);
            // (errors are ignored without pedantic hinting)
            let _ = self.exec.run_context();
            *zone = std::mem::take(&mut self.exec.pts);
            // `current.outline.tags[0]`: the glyph's first point, or for a
            // composite glyph the place of pp1, which is dropped
            let t = ((self.exec.gs.scan_type << 5) as u8) | TAG_HAS_SCANMODE;
            if is_composite {
                zone.tags[n - 4] |= t;
            } else {
                zone.tags[0] |= t;
            }
        }
        if self.exec.backward_compatibility != 0 {
            return;
        }
        self.pp.copy_from_slice(&zone.cur[n - 4..n]);
    }

    /// The composite branch of `load_truetype_glyph`.
    fn load_composite(&mut self, gid: u32, h: &GlyphHeader, recurse_count: u32) -> Result<(), FontError> {
        // the list of composites being loaded, to catch recursion
        self.composites.truncate(recurse_count as usize);
        if self.composites.contains(&gid) {
            return Err(FontError("invalid composite".into()));
        }
        self.composites.push(gid);
        let start_point = self.points.len();
        let start_contour = self.contours.len();
        let (subs, ins_pos) = self.sfnt.read_composite_glyph(h)?;
        self.scale_pp();
        let mut num_points = start_point;
        for sub in &subs {
            let saved = (self.pp, self.linear);
            let num_base_points = self.points.len();
            self.load(sub.index, recurse_count + 1)?;
            if sub.flags & USE_MY_METRICS == 0 {
                (self.pp, self.linear) = saved;
            }
            num_points = self.points.len();
            if num_points == num_base_points {
                continue;
            }
            // TT_Process_Composite_Component
            let mut pts: Vec<(i64, i64)> = self.points.iter().map(|v| (v.x, v.y)).collect();
            let (mut x, mut y) = sub.offset(&mut pts, start_point, num_base_points, self.x_scale, self.y_scale)?;
            if sub.flags & super::sfnt::ARGS_ARE_XY_VALUES != 0 && sub.flags & ROUND_XY_TO_GRID != 0 && self.hinted {
                if self.exec.backward_compatibility == 0 {
                    x = pix_round(x);
                }
                y = pix_round(y);
            }
            for (v, p) in self.points[num_base_points..].iter_mut().zip(&pts[num_base_points..]) {
                v.x = p.0.wrapping_add(x);
                v.y = p.1.wrapping_add(y);
            }
        }
        if self.hinted && num_points > start_point && subs.last().is_some_and(|s| s.flags & WE_HAVE_INSTR != 0) {
            self.process_composite_glyph(h, ins_pos, start_point, start_contour)?;
        }
        if subs.first().is_some_and(|s| s.flags & OVERLAP_COMPOUND != 0) {
            self.overlap = true;
        }
        Ok(())
    }

    /// `TT_Process_Composite_Glyph`
    fn process_composite_glyph(
        &mut self,
        h: &GlyphHeader,
        ins_pos: usize,
        start_point: usize,
        start_contour: usize,
    ) -> Result<(), FontError> {
        let d = &self.sfnt.data;
        if ins_pos + 2 > d.len() {
            return Err(FontError("invalid composite".into()));
        }
        let n_ins = u16::from_be_bytes([d[ins_pos], d[ins_pos + 1]]) as usize;
        if n_ins == 0 {
            return Ok(());
        }
        if n_ins > h.len {
            return Err(FontError("too many hints".into()));
        }
        let at = ins_pos + 2;
        if at + n_ins > d.len() {
            return Err(FontError("invalid composite".into()));
        }
        let ins: Arc<[u8]> = Arc::from(&d[at..at + n_ins]);
        let n = self.points.len() - start_point + 4;
        let mut cur: Vec<Vector> = self.points[start_point..].to_vec();
        cur.extend_from_slice(&self.pp);
        let mut tags: Vec<u8> = self.tags[start_point..].iter().map(|t| t & !TAG_TOUCH_BOTH).collect();
        tags.extend_from_slice(&[0; 4]);
        let mut zone = Zone {
            n_points: n,
            org: Vec::new(),
            cur,
            orus: Vec::new(),
            tags,
            contours: self.contours[start_contour..].to_vec(),
            first_point: start_point,
        };
        self.hint(&mut zone, ins, true);
        self.points.truncate(start_point);
        self.points.extend_from_slice(&zone.cur[..n - 4]);
        self.tags.truncate(start_point);
        self.tags.extend_from_slice(&zone.tags[..n - 4]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::font::face::load_flags::{DEFAULT, NO_AUTOHINT, NO_HINTING};
    use crate::font::outline::FtMatrix;
    use crate::font::{FontData, FtFont};
    use std::sync::Arc;

    fn font(name: &str, size: f64, dpi: f64) -> FtFont {
        let path = format!("{}/python/matplotlib_rs/mpl-data/fonts/ttf/{name}", env!("CARGO_MANIFEST_DIR"));
        let data = FontData::from_bytes(std::fs::read(path).unwrap(), 0).unwrap();
        let mut f = FtFont::new(Arc::new(data));
        f.set_size(size, dpi);
        f
    }

    /// (width, height, horiBearingX, horiBearingY, horiAdvance,
    /// linearHoriAdvance, bbox), the number of path vertices and a checksum
    /// of them, as matplotlib's `FT2Font.load_glyph` and `get_path` give them.
    #[allow(clippy::type_complexity)]
    fn load(f: &FtFont, c: char, flags: u32) -> ((i64, i64, i64, i64, i64, i64, (i64, i64, i64, i64)), usize, i64) {
        let (o, m) = f.load_glyph_full(f.glyph_index(c as u32), flags).unwrap();
        let (v, _) = o.decompose().unwrap();
        let sum = v.iter().map(|p| (p[0] * 64.0).round() as i64 * 31 + (p[1] * 64.0).round() as i64 * 7).sum();
        let b = m.bbox;
        ((m.width, m.height, m.hori_bearing_x, m.hori_bearing_y, m.hori_advance, m.linear_hori_advance,
          (b.x_min, b.y_min, b.x_max, b.y_max)), v.len(), sum)
    }

    #[test]
    fn hinted_glyphs_match_freetype() {
        // FreeType 2.14.3 (matplotlib 3.11.2's FT2Font, LoadFlags.DEFAULT)
        let cases: [(&str, char, f64, f64, _, usize, i64); 6] = [
            ("DejaVuSans.ttf", 'a', 10.0, 100.0, (512, 512, 0, 512, 576, 557848, (54, 0, 468, 512)), 52, 488386),
            ("DejaVuSans.ttf", 'g', 7.0, 100.0, (384, 448, 0, 320, 384, 404300, (35, -128, 348, 320)), 57, 372516),
            // a composite glyph
            ("DejaVuSans.ttf", 'Å', 12.0, 100.0, (768, 1024, 0, 1024, 768, 747434, (9, 0, 735, 1024)), 48, 748257),
            ("DejaVuSerif-Italic.ttf", 'f', 9.0, 150.0, (768, 1216, -128, 960, 448, 454800, (-74, -253, 630, 924)), 41, 552974),
            ("cmr10.ttf", 'x', 12.0, 100.0, (576, 448, 0, 448, 576, 575647, (13, 0, 551, 448)), 62, 612027),
            ("cmex10.ttf", '\u{a1}', 10.0, 100.0, (256, 1152, 128, 64, 384, 416941, (135, -1031, 370, 36)), 38, 218538),
        ];
        for (name, c, size, dpi, metrics, n, sum) in cases {
            let f = font(name, size, dpi);
            assert_eq!(load(&f, c, DEFAULT), (metrics, n, sum), "{name} {c:?} at {size}@{dpi}");
        }
    }

    #[test]
    fn hinting_changes_outlines_and_advances() {
        let mut f = font("DejaVuSans.ttf", 10.0, 100.0);
        let (hinted, unhinted) = (load(&f, 'a', DEFAULT), load(&f, 'a', NO_HINTING));
        assert_ne!(hinted, unhinted);
        // hb-ft's advances: grid-fitted when hinted
        let gid = f.glyph_index('a' as u32);
        assert_eq!(f.hb_ft_advance(gid), 545);
        f.load_flags = DEFAULT;
        assert_eq!(f.hb_ft_advance(gid), 576);
    }

    #[test]
    fn autohinted_fonts_load_unhinted() {
        // STIX has no hinting programs: FreeType's autohinter (not ported)
        // hints it, unless the transform rotates it or with NO_AUTOHINT
        let mut f = font("STIXGeneral.ttf", 10.0, 100.0);
        assert!(!f.hints_natively(DEFAULT));
        assert_eq!(load(&f, 'a', DEFAULT), load(&f, 'a', NO_HINTING));
        assert!(f.hints_natively(NO_AUTOHINT));
        f.set_transform(FtMatrix { xx: 56756, xy: -32768, yx: 32768, yy: 56756 }, (0, 0));
        assert!(f.hints_natively(DEFAULT));
        f.set_transform(FtMatrix { xx: 0, xy: -65536, yx: 65536, yy: 0 }, (0, 0));
        assert!(!f.hints_natively(DEFAULT));
        assert!(font("DejaVuSans.ttf", 10.0, 100.0).hints_natively(DEFAULT));
    }
}
