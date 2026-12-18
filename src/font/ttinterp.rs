//! FreeType 2.14.3's TrueType bytecode interpreter (`src/truetype/ttinterp.c`)
//! as matplotlib's bundled FreeType runs it: interpreter version 40 (minimal
//! subpixel hinting), in backward compatibility mode unless a font's `prep`
//! turns it off or the target is monochrome.  Ported instruction by
//! instruction for bit-identical hinted outlines.  Only square pixels are
//! supported (matplotlib never asks for others).

use std::sync::Arc;

use super::outline::{div_fix, mul_div, mul_fix};

pub const TAG_ON: u8 = 0x01;
pub const TAG_HAS_SCANMODE: u8 = 0x04;
pub const TAG_TOUCH_X: u8 = 0x08;
pub const TAG_TOUCH_Y: u8 = 0x10;
pub const TAG_TOUCH_BOTH: u8 = TAG_TOUCH_X | TAG_TOUCH_Y;

/// `FT_RENDER_MODE_*`, the target of `FT_LOAD_TARGET_*`
pub const MODE_NORMAL: u8 = 0;
pub const MODE_LIGHT: u8 = 1;
pub const MODE_MONO: u8 = 2;
pub const MODE_LCD: u8 = 3;
pub const MODE_LCD_V: u8 = 4;

pub const RANGE_FONT: u8 = 1;
pub const RANGE_CVT: u8 = 2;
pub const RANGE_GLYPH: u8 = 3;

/// `TT_CONFIG_OPTION_MAX_RUNNABLE_OPCODES`
const MAX_RUNNABLE_OPCODES: u64 = 1_000_000;
/// `exec->callSize`
const CALL_SIZE: usize = 32;

/// `Pop_Push_Count`: (pops << 4) | pushes for each opcode.
#[rustfmt::skip]
static POP_PUSH_COUNT: [u8; 256] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x02, 0x02, 0x00, 0x50,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00, 0x10, 0x00, 0x10, 0x10, 0x10, 0x10,
    0x12, 0x10, 0x00, 0x22, 0x01, 0x11, 0x10, 0x20, 0x00, 0x10, 0x20, 0x10, 0x10, 0x00, 0x10, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x00, 0x20, 0x20, 0x00, 0x00, 0x20, 0x20,
    0x00, 0x00, 0x20, 0x11, 0x20, 0x11, 0x11, 0x11, 0x20, 0x21, 0x21, 0x01, 0x01, 0x00, 0x00, 0x10,
    0x21, 0x21, 0x21, 0x21, 0x21, 0x21, 0x11, 0x11, 0x10, 0x00, 0x21, 0x21, 0x11, 0x10, 0x10, 0x10,
    0x21, 0x21, 0x21, 0x21, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
    0x20, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x20, 0x20, 0x00, 0x00, 0x00, 0x00, 0x10, 0x10,
    0x00, 0x20, 0x20, 0x00, 0x00, 0x10, 0x20, 0x20, 0x11, 0x10, 0x33, 0x21, 0x21, 0x10, 0x20, 0x00,
    0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
];

/// `opcode_length`
#[inline]
fn opcode_length(op: u8) -> i64 {
    match op {
        0x40 => -1,
        0x41 => -2,
        0xB0..=0xB7 => (op - 0xB0) as i64 + 2,
        0xB8..=0xBF => 2 * (op - 0xB8) as i64 + 3,
        _ => 1,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidReference,
    TooFewArguments,
    StackOverflow,
    CodeOverflow,
    BadArgument,
    InvalidCodeRange,
    InvalidOpcode,
    DivideByZero,
    DebugOpcode,
    EndfInExecStream,
    NestedDefs,
    TooManyFunctionDefs,
    TooManyInstructionDefs,
    DefInGlyfBytecode,
    ExecutionTooLong,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vector {
    pub x: i64,
    pub y: i64,
}

/// `FT_UnitVector` (2.14 fixed point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitVector {
    pub x: i16,
    pub y: i16,
}

/// `TT_GraphicsState` (without the always-zero engine compensations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsState {
    pub rp0: u16,
    pub rp1: u16,
    pub rp2: u16,
    pub dual_vector: UnitVector,
    pub proj_vector: UnitVector,
    pub free_vector: UnitVector,
    pub loop_count: i64,
    pub minimum_distance: i64,
    pub round_state: i32,
    pub auto_flip: bool,
    pub control_value_cutin: i64,
    pub single_width_cutin: i64,
    pub single_width_value: i64,
    pub delta_base: u16,
    pub delta_shift: u16,
    pub instruct_control: u8,
    pub scan_control: bool,
    pub scan_type: i32,
    pub gep0: u16,
    pub gep1: u16,
    pub gep2: u16,
}

/// `tt_default_graphics_state`
pub const DEFAULT_GS: GraphicsState = GraphicsState {
    rp0: 0,
    rp1: 0,
    rp2: 0,
    dual_vector: UnitVector { x: 0x4000, y: 0 },
    proj_vector: UnitVector { x: 0x4000, y: 0 },
    free_vector: UnitVector { x: 0x4000, y: 0 },
    loop_count: 1,
    minimum_distance: 64,
    round_state: ROUND_TO_GRID,
    auto_flip: true,
    control_value_cutin: 68,
    single_width_cutin: 0,
    single_width_value: 0,
    delta_base: 9,
    delta_shift: 3,
    instruct_control: 0,
    scan_control: false,
    scan_type: 0,
    gep0: 1,
    gep1: 1,
    gep2: 1,
};

const ROUND_TO_HALF_GRID: i32 = 0;
const ROUND_TO_GRID: i32 = 1;
const ROUND_TO_DOUBLE_GRID: i32 = 2;
const ROUND_DOWN_TO_GRID: i32 = 3;
const ROUND_UP_TO_GRID: i32 = 4;
const ROUND_OFF: i32 = 5;
const ROUND_SUPER: i32 = 6;
const ROUND_SUPER_45: i32 = 7;

/// `TT_GlyphZoneRec`: `contours` hold end points numbered from the whole
/// outline's first point, `first_point` is where the zone starts in it.
#[derive(Clone, Debug, Default)]
pub struct Zone {
    pub n_points: usize,
    pub org: Vec<Vector>,
    pub cur: Vec<Vector>,
    pub orus: Vec<Vector>,
    pub tags: Vec<u8>,
    pub contours: Vec<u16>,
    pub first_point: usize,
}

impl Zone {
    /// `tt_glyphzone_new` (zeroed).
    pub fn new(n_points: usize) -> Zone {
        Zone {
            n_points,
            org: vec![Vector::default(); n_points],
            cur: vec![Vector::default(); n_points],
            orus: vec![Vector::default(); n_points],
            tags: vec![0; n_points],
            contours: Vec::new(),
            first_point: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoneId {
    Twilight,
    Pts,
}

#[derive(Clone, Copy, Debug, Default)]
struct DefRecord {
    range: u8,
    start: i64,
    end: i64,
    opc: u32,
    active: bool,
}

#[derive(Clone, Copy, Debug)]
struct CallRec {
    caller_range: u8,
    caller_ip: i64,
    cur_count: i64,
    idef: bool,
    def: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundFn {
    HalfGrid,
    Grid,
    DoubleGrid,
    UpToGrid,
    DownToGrid,
    Off,
    Super,
    Super45,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    X,
    Y,
    Any,
}

/// The size metrics the interpreter sees (`FT_Size_Metrics` subset).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    pub x_ppem: u16,
    pub y_ppem: u16,
    pub x_scale: i64,
    pub y_scale: i64,
}

/// `TT_Size_Metrics`
#[derive(Clone, Copy, Debug, Default)]
pub struct TtMetrics {
    pub ppem: i64,
    pub scale: i64,
}

#[inline]
fn pix_floor(x: i64) -> i64 {
    x & !63
}

#[inline]
pub fn pix_round(x: i64) -> i64 {
    pix_floor(x.wrapping_add(32))
}

#[inline]
fn pix_ceil(x: i64) -> i64 {
    pix_floor(x.wrapping_add(63))
}

/// `TT_MulFix14` (64-bit)
#[inline]
fn mul_fix14(a: i64, b: i16) -> i64 {
    let ab = a.wrapping_mul(b as i64);
    let ab = ab.wrapping_add(0x2000 + (ab >> 63));
    ab >> 14
}

/// `TT_DotFix14` (64-bit)
#[inline]
fn dot_fix14(ax: i64, ay: i64, bx: i16, by: i16) -> i64 {
    let c = ax.wrapping_mul(bx as i64).wrapping_add(ay.wrapping_mul(by as i64));
    let c = c.wrapping_add(0x2000 + (c >> 63));
    c >> 14
}

#[inline]
fn move_sign(x: i64, s: &mut i32) -> u64 {
    if x < 0 {
        *s = -*s;
        0u64.wrapping_sub(x as u64)
    } else {
        x as u64
    }
}

/// `FT_MulDiv_No_Round` (64-bit)
fn mul_div_no_round(a: i64, b: i64, c: i64) -> i64 {
    let mut s = 1;
    let a = move_sign(a, &mut s);
    let b = move_sign(b, &mut s);
    let c = move_sign(c, &mut s);
    let d = if c > 0 { a.wrapping_mul(b) / c } else { 0x7FFF_FFFF } as i64;
    if s < 0 {
        d.wrapping_neg()
    } else {
        d
    }
}

/// `FT_Vector_NormLen`: the vector scaled to unit length (16.16).
fn vector_norm_len(vx: i64, vy: i64) -> (i64, i64) {
    let x_ = vx as i32;
    let y_ = vy as i32;
    let (mut sx, mut sy) = (1i64, 1i64);
    let mut x: u32 = if x_ < 0 {
        sx = -1;
        0u32.wrapping_sub(x_ as u32)
    } else {
        x_ as u32
    };
    let mut y: u32 = if y_ < 0 {
        sy = -1;
        0u32.wrapping_sub(y_ as u32)
    } else {
        y_ as u32
    };
    if x == 0 {
        return (vx, if y > 0 { sy * 0x10000 } else { vy });
    } else if y == 0 {
        return (if x > 0 { sx * 0x10000 } else { vx }, vy);
    }
    let mut l: u32 = if x > y { x.wrapping_add(y >> 1) } else { y.wrapping_add(x >> 1) };
    let mut shift: i32 = l.leading_zeros() as i32;
    shift -= 15 + ((l as u64) >= (0xAAAA_AAAAu64 >> shift)) as i32;
    if shift > 0 {
        x <<= shift;
        y <<= shift;
        l = if x > y { x.wrapping_add(y >> 1) } else { y.wrapping_add(x >> 1) };
    } else {
        x >>= -shift;
        y >>= -shift;
        l >>= -shift;
    }
    let mut b: i32 = 0x10000i32.wrapping_sub(l as i32);
    let xs = x as i32;
    let ys = y as i32;
    let (mut u, mut v);
    loop {
        u = xs.wrapping_add(xs.wrapping_mul(b) >> 16) as u32;
        v = ys.wrapping_add(ys.wrapping_mul(b) >> 16) as u32;
        let mut z: i32 = (u.wrapping_mul(u).wrapping_add(v.wrapping_mul(v)) as i32).wrapping_neg() / 0x200;
        z = z.wrapping_mul((0x10000i32.wrapping_add(b)) >> 8) / 0x10000;
        b = b.wrapping_add(z);
        if z <= 0 {
            break;
        }
    }
    (if sx < 0 { -(u as i64) } else { u as i64 }, if sy < 0 { -(v as i64) } else { v as i64 })
}

/// `Normalize`: None (vector unchanged) for a null vector.
fn normalize(vx: i64, vy: i64) -> Option<UnitVector> {
    if vx == 0 && vy == 0 {
        return None;
    }
    let (x, y) = vector_norm_len(vx, vy);
    Some(UnitVector { x: (x / 4) as i16, y: (y / 4) as i16 })
}

/// The interpreter state: the size's (`TT_Size` and its execution context,
/// kept from one glyph to the next) and that of the current run.
#[derive(Clone)]
pub struct Exec {
    // -- the size
    /// `*size->metrics` (hinted metrics)
    pub size_metrics: Metrics,
    pub tt: TtMetrics,
    pub point_size: i64,
    /// `size->GS`
    pub size_gs: GraphicsState,
    pub twilight: Zone,
    /// the scaled CVT and the storage area of the size
    pub cvt: Vec<i64>,
    pub storage: Vec<i64>,
    fdefs: Vec<DefRecord>,
    num_fdefs: usize,
    max_fdefs: usize,
    idefs: Vec<DefRecord>,
    num_idefs: usize,
    max_idefs: usize,
    max_func: u32,
    max_ins: u32,
    stack: Vec<i64>,
    stack_size: i64,
    ranges: [Option<Arc<[u8]>>; 3],
    num_glyphs: u64,
    period: i64,
    phase: i64,
    threshold: i64,
    // -- the glyph being loaded
    /// `exec->metrics` (scales changed for composite glyph programs)
    pub metrics: Metrics,
    /// `exec->mode`, the render mode the programs are told of
    pub mode: u8,
    pub backward_compatibility: u8,
    glyf_cvt: Option<Vec<i64>>,
    glyf_storage: Option<Vec<i64>>,
    twilight_n: usize,
    pub pts: Zone,
    pub is_composite: bool,
    // -- the current run
    pub gs: GraphicsState,
    zp0: ZoneId,
    zp1: ZoneId,
    zp2: ZoneId,
    cur_range: u8,
    ini_range: u8,
    code: Arc<[u8]>,
    ip: i64,
    code_size: i64,
    opcode: u8,
    length: i64,
    top: i64,
    new_top: i64,
    args: i64,
    call_stack: Vec<CallRec>,
    call_top: usize,
    loopcall_counter: u64,
    loopcall_counter_max: u64,
    neg_jump_counter: u64,
    neg_jump_counter_max: u64,
    round_fn: RoundFn,
    move_kind: Axis,
    proj_kind: Axis,
    dual_kind: Axis,
    move_vector: (i64, i64),
    error: Option<Error>,
}

/// The `maxp` values the interpreter sizes its arrays from.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaxProfile {
    pub max_function_defs: u16,
    pub max_instruction_defs: u16,
    pub max_stack_elements: u16,
    pub max_storage: u16,
    pub max_twilight_points: u16,
}

impl Exec {
    /// `tt_size_init_bytecode` without running `fpgm`.
    pub fn new(maxp: &MaxProfile, cvt_size: usize, num_glyphs: u64) -> Exec {
        let max_fdefs = maxp.max_function_defs as usize;
        let max_idefs = maxp.max_instruction_defs as usize;
        let mse = maxp.max_stack_elements as i64;
        let stack_size = mse + (mse / 2).max(128);
        let n_twilight = maxp.max_twilight_points as usize + 4;
        Exec {
            size_metrics: Metrics::default(),
            tt: TtMetrics::default(),
            point_size: 0,
            size_gs: DEFAULT_GS,
            twilight: Zone::new(n_twilight),
            cvt: vec![0; cvt_size],
            storage: vec![0; maxp.max_storage as usize],
            fdefs: vec![DefRecord::default(); max_fdefs],
            num_fdefs: 0,
            max_fdefs,
            idefs: vec![DefRecord::default(); max_idefs],
            num_idefs: 0,
            max_idefs,
            max_func: 0,
            max_ins: 0,
            stack: vec![0; stack_size as usize + 1],
            stack_size,
            ranges: [None, None, None],
            num_glyphs,
            period: 0,
            phase: 0,
            threshold: 0,
            metrics: Metrics::default(),
            mode: MODE_NORMAL,
            backward_compatibility: 0,
            glyf_cvt: None,
            glyf_storage: None,
            twilight_n: n_twilight,
            pts: Zone::default(),
            is_composite: false,
            gs: DEFAULT_GS,
            zp0: ZoneId::Pts,
            zp1: ZoneId::Pts,
            zp2: ZoneId::Pts,
            cur_range: 0,
            ini_range: 0,
            code: Arc::from(Vec::new()),
            ip: 0,
            code_size: 0,
            opcode: 0,
            length: 0,
            top: 0,
            new_top: 0,
            args: 0,
            call_stack: vec![
                CallRec { caller_range: 0, caller_ip: 0, cur_count: 0, idef: false, def: 0 };
                CALL_SIZE
            ],
            call_top: 0,
            loopcall_counter: 0,
            loopcall_counter_max: 0,
            neg_jump_counter: 0,
            neg_jump_counter_max: 0,
            round_fn: RoundFn::Grid,
            move_kind: Axis::X,
            proj_kind: Axis::X,
            dual_kind: Axis::X,
            move_vector: (0, 0),
            error: None,
        }
    }

    /// `TT_Load_Context`: start a glyph (or a size program) from the size.
    pub fn load_context(&mut self) {
        self.glyf_cvt = None;
        self.glyf_storage = None;
        self.metrics = self.size_metrics;
        self.twilight_n = self.twilight.n_points;
    }

    /// `TT_Save_Context`
    pub fn save_context(&mut self) {
        let g = self.gs;
        let s = &mut self.size_gs;
        s.minimum_distance = g.minimum_distance;
        s.control_value_cutin = g.control_value_cutin;
        s.single_width_cutin = g.single_width_cutin;
        s.single_width_value = g.single_width_value;
        s.delta_base = g.delta_base;
        s.delta_shift = g.delta_shift;
        s.auto_flip = g.auto_flip;
        s.instruct_control = g.instruct_control;
        s.scan_control = g.scan_control;
        s.scan_type = g.scan_type;
    }

    /// `TT_Set_CodeRange`
    pub fn set_code_range(&mut self, range: u8, code: Arc<[u8]>) {
        self.code_size = code.len() as i64;
        self.ranges[range as usize - 1] = Some(code.clone());
        self.code = code;
        self.ip = 0;
        self.cur_range = range;
        self.ini_range = range;
    }

    /// `TT_Clear_CodeRange`
    pub fn clear_code_range(&mut self, range: u8) {
        self.ranges[range as usize - 1] = None;
    }

    /// The CVT entries of the size (`face->cvt`, unscaled) scaled for `prep`.
    pub fn scale_cvt(&mut self, face_cvt: &[i16]) {
        for (c, &f) in self.cvt.iter_mut().zip(face_cvt) {
            *c = mul_fix(f as i64, self.tt.scale);
        }
    }

    /// `TT_Run_Context` (with the size's graphics state).
    pub fn run_context(&mut self) -> Result<(), Error> {
        self.zp0 = ZoneId::Pts;
        self.zp1 = ZoneId::Pts;
        self.zp2 = ZoneId::Pts;
        let num_twilight_points = 30.max(2 * (self.pts.n_points + self.cvt.len()));
        if self.twilight_n > num_twilight_points {
            self.twilight_n = num_twilight_points.min(0xFFFF);
        }
        self.loopcall_counter = 0;
        self.neg_jump_counter = 0;
        let cvt_size = self.cvt.len() as u64;
        self.loopcall_counter_max = if self.pts.n_points > 0 {
            50.max(10 * self.pts.n_points as u64) + 50.max(cvt_size / 10)
        } else {
            300 + 22 * cvt_size
        };
        if self.loopcall_counter_max > 100 * self.num_glyphs {
            self.loopcall_counter_max = 100 * self.num_glyphs;
        }
        self.neg_jump_counter_max = self.loopcall_counter_max;
        self.gs = self.size_gs;
        self.round_fn = RoundFn::Grid;
        self.compute_funcs();
        self.backward_compatibility &= !0x3;
        self.top = 0;
        self.call_top = 0;
        self.run_ins()
    }

    #[inline]
    fn zn(&self, z: ZoneId) -> usize {
        match z {
            ZoneId::Twilight => self.twilight_n,
            ZoneId::Pts => self.pts.n_points,
        }
    }

    #[inline]
    fn zone(&self, z: ZoneId) -> &Zone {
        match z {
            ZoneId::Twilight => &self.twilight,
            ZoneId::Pts => &self.pts,
        }
    }

    #[inline]
    fn zone_mut(&mut self, z: ZoneId) -> &mut Zone {
        match z {
            ZoneId::Twilight => &mut self.twilight,
            ZoneId::Pts => &mut self.pts,
        }
    }

    #[inline]
    fn cvt_ref(&self) -> &[i64] {
        self.glyf_cvt.as_deref().unwrap_or(&self.cvt)
    }

    #[inline]
    fn cvt_mut(&mut self) -> &mut [i64] {
        match &mut self.glyf_cvt {
            Some(c) => c,
            None => &mut self.cvt,
        }
    }

    #[inline]
    fn storage_ref(&self) -> &[i64] {
        self.glyf_storage.as_deref().unwrap_or(&self.storage)
    }

    /// `Compute_Funcs`
    fn compute_funcs(&mut self) {
        let pv = self.gs.proj_vector;
        let fv = self.gs.free_vector;
        let f_dot_p = (pv.x as i64 * fv.x as i64 + pv.y as i64 * fv.y as i64 + 0x2000) >> 14;
        self.move_vector = if f_dot_p >= 0x3FFE {
            (fv.x as i64 * 4, fv.y as i64 * 4)
        } else if -0x400 < f_dot_p && f_dot_p < 0x400 {
            (0, 0)
        } else {
            (fv.x as i64 * 0x10000 / f_dot_p, fv.y as i64 * 0x10000 / f_dot_p)
        };
        self.move_kind = if f_dot_p >= 0x3FFE && fv.x == 0x4000 {
            Axis::X
        } else if f_dot_p >= 0x3FFE && fv.y == 0x4000 {
            Axis::Y
        } else {
            Axis::Any
        };
        self.proj_kind = axis_of(pv);
        self.dual_kind = axis_of(self.gs.dual_vector);
    }

    #[inline]
    fn project(&self, dx: i64, dy: i64) -> i64 {
        match self.proj_kind {
            Axis::X => dx,
            Axis::Y => dy,
            Axis::Any => dot_fix14(dx, dy, self.gs.proj_vector.x, self.gs.proj_vector.y),
        }
    }

    #[inline]
    fn dual_project(&self, dx: i64, dy: i64) -> i64 {
        match self.dual_kind {
            Axis::X => dx,
            Axis::Y => dy,
            Axis::Any => dot_fix14(dx, dy, self.gs.dual_vector.x, self.gs.dual_vector.y),
        }
    }

    /// `PROJECT(v1, v2)`
    #[inline]
    fn project_diff(&self, a: Vector, b: Vector) -> i64 {
        self.project(a.x.wrapping_sub(b.x), a.y.wrapping_sub(b.y))
    }

    /// `DUALPROJ(v1, v2)`
    #[inline]
    fn dual_diff(&self, a: Vector, b: Vector) -> i64 {
        self.dual_project(a.x.wrapping_sub(b.x), a.y.wrapping_sub(b.y))
    }

    /// `exc->func_move`
    fn func_move(&mut self, z: ZoneId, point: usize, distance: i64) {
        let bc = self.backward_compatibility;
        let kind = self.move_kind;
        let (vx, vy) = self.move_vector;
        let zone = self.zone_mut(z);
        match kind {
            Axis::X => {
                if bc == 0 {
                    zone.cur[point].x = zone.cur[point].x.wrapping_add(distance);
                }
                zone.tags[point] |= TAG_TOUCH_X;
            }
            Axis::Y => {
                if bc != 0x7 {
                    zone.cur[point].y = zone.cur[point].y.wrapping_add(distance);
                }
                zone.tags[point] |= TAG_TOUCH_Y;
            }
            Axis::Any => {
                if vx != 0 {
                    if bc == 0 {
                        zone.cur[point].x = zone.cur[point].x.wrapping_add(mul_fix(distance, vx));
                    }
                    zone.tags[point] |= TAG_TOUCH_X;
                }
                if vy != 0 {
                    if bc != 0x7 {
                        zone.cur[point].y = zone.cur[point].y.wrapping_add(mul_fix(distance, vy));
                    }
                    zone.tags[point] |= TAG_TOUCH_Y;
                }
            }
        }
    }

    /// `exc->func_move_orig`
    fn func_move_orig(&mut self, z: ZoneId, point: usize, distance: i64) {
        let kind = self.move_kind;
        let (vx, vy) = self.move_vector;
        let zone = self.zone_mut(z);
        match kind {
            Axis::X => zone.org[point].x = zone.org[point].x.wrapping_add(distance),
            Axis::Y => zone.org[point].y = zone.org[point].y.wrapping_add(distance),
            Axis::Any => {
                if vx != 0 {
                    zone.org[point].x = zone.org[point].x.wrapping_add(mul_fix(distance, vx));
                }
                if vy != 0 {
                    zone.org[point].y = zone.org[point].y.wrapping_add(mul_fix(distance, vy));
                }
            }
        }
    }

    /// `exc->func_round` (the engine compensation is always 0)
    fn round(&self, distance: i64) -> i64 {
        let d = distance;
        match self.round_fn {
            RoundFn::Off => round_none(d),
            RoundFn::Grid => {
                if d >= 0 {
                    pix_round(d).max(0)
                } else {
                    pix_round(d.wrapping_neg()).wrapping_neg().min(0)
                }
            }
            RoundFn::HalfGrid => {
                if d >= 0 {
                    let v = pix_floor(d).wrapping_add(32);
                    if v < 0 {
                        32
                    } else {
                        v
                    }
                } else {
                    let v = pix_floor(d.wrapping_neg()).wrapping_add(32).wrapping_neg();
                    if v > 0 {
                        -32
                    } else {
                        v
                    }
                }
            }
            RoundFn::DownToGrid => {
                if d >= 0 {
                    pix_floor(d).max(0)
                } else {
                    pix_floor(d.wrapping_neg()).wrapping_neg().min(0)
                }
            }
            RoundFn::UpToGrid => {
                if d >= 0 {
                    pix_ceil(d).max(0)
                } else {
                    pix_ceil(d.wrapping_neg()).wrapping_neg().min(0)
                }
            }
            RoundFn::DoubleGrid => {
                if d >= 0 {
                    (d.wrapping_add(16) & !31).max(0)
                } else {
                    (d.wrapping_neg().wrapping_add(16) & !31).wrapping_neg().min(0)
                }
            }
            RoundFn::Super => {
                if d >= 0 {
                    let v = d.wrapping_add(self.threshold - self.phase) & -self.period;
                    let v = v.wrapping_add(self.phase);
                    if v < 0 {
                        self.phase
                    } else {
                        v
                    }
                } else {
                    let v = ((self.threshold - self.phase).wrapping_sub(d) & -self.period).wrapping_neg();
                    let v = v.wrapping_sub(self.phase);
                    if v > 0 {
                        -self.phase
                    } else {
                        v
                    }
                }
            }
            RoundFn::Super45 => {
                if d >= 0 {
                    let v = (d.wrapping_add(self.threshold - self.phase) / self.period) * self.period;
                    let v = v.wrapping_add(self.phase);
                    if v < 0 {
                        self.phase
                    } else {
                        v
                    }
                } else {
                    let v = (((self.threshold - self.phase).wrapping_sub(d) / self.period) * self.period).wrapping_neg();
                    let v = v.wrapping_sub(self.phase);
                    if v > 0 {
                        -self.phase
                    } else {
                        v
                    }
                }
            }
        }
    }

    /// `SetSuperRound`
    fn set_super_round(&mut self, grid_period: i64, selector: i64) {
        self.period = match selector & 0xC0 {
            0 => grid_period / 2,
            0x40 => grid_period,
            0x80 => grid_period * 2,
            _ => grid_period,
        };
        self.phase = match selector & 0x30 {
            0 => 0,
            0x10 => self.period / 4,
            0x20 => self.period / 2,
            _ => self.period * 3 / 4,
        };
        self.threshold = if selector & 0x0F == 0 {
            self.period - 1
        } else {
            ((selector & 0x0F) - 4) * self.period / 8
        };
        self.period >>= 8;
        self.phase >>= 8;
        self.threshold >>= 8;
    }

    /// `Modify_CVT_Check`
    fn modify_cvt_check(&mut self) {
        if self.ini_range == RANGE_GLYPH && self.glyf_cvt.is_none() {
            self.glyf_cvt = Some(self.cvt.clone());
        }
    }

    /// `Ins_Goto_CodeRange`
    fn goto_code_range(&mut self, range: u8, ip: i64) -> bool {
        if !(1..=3).contains(&range) {
            self.error = Some(Error::BadArgument);
            return false;
        }
        let Some(code) = self.ranges[range as usize - 1].clone() else {
            self.error = Some(Error::InvalidCodeRange);
            return false;
        };
        if ip > code.len() as i64 {
            self.error = Some(Error::CodeOverflow);
            return false;
        }
        self.code_size = code.len() as i64;
        self.code = code;
        self.ip = ip;
        self.length = 0;
        self.cur_range = range;
        true
    }

    /// `SkipCode`
    fn skip_code(&mut self) -> bool {
        self.ip += self.length;
        if self.ip < self.code_size {
            self.opcode = self.code[self.ip as usize];
            self.length = opcode_length(self.opcode);
            if self.length < 0 {
                if self.ip + 1 >= self.code_size {
                    self.error = Some(Error::CodeOverflow);
                    return false;
                }
                self.length = 2 - self.length * self.code[self.ip as usize + 1] as i64;
            }
            return true;
        }
        self.error = Some(Error::CodeOverflow);
        false
    }

    /// `TT_RunIns`
    fn run_ins(&mut self) -> Result<(), Error> {
        let mut ins_counter: u64 = 0;
        loop {
            ins_counter += 1;
            if ins_counter > MAX_RUNNABLE_OPCODES {
                return Err(Error::ExecutionTooLong);
            }
            self.error = None;
            self.opcode = self.code[self.ip as usize];
            self.length = 1;
            let pp = POP_PUSH_COUNT[self.opcode as usize];
            let pops = (pp >> 4) as i64;
            self.args = self.top - pops;
            if self.args < 0 {
                for i in 0..pops as usize {
                    self.stack[i] = 0;
                }
                self.args = 0;
            }
            self.new_top = self.args + (pp & 15) as i64;
            if self.new_top > self.stack_size {
                return Err(Error::StackOverflow);
            }
            self.execute();
            if let Some(e) = self.error {
                // (an instruction defined by IDEF was already looked for)
                return Err(e);
            }
            self.top = self.new_top;
            self.ip += self.length;
            if self.ip >= self.code_size {
                return if self.call_top > 0 { Err(Error::CodeOverflow) } else { Ok(()) };
            }
        }
    }

    #[inline]
    fn arg(&self, k: usize) -> i64 {
        self.stack[self.args as usize + k]
    }

    #[inline]
    fn set_arg(&mut self, k: usize, v: i64) {
        let a = self.args as usize;
        self.stack[a + k] = v;
    }

    fn execute(&mut self) {
        let op = self.opcode;
        match op {
            0x00..=0x05 => self.ins_sxytca(),
            0x06 | 0x07 => {
                // SPVTL
                if let Some(v) = self.sxvtl(self.arg(1) as u16, self.arg(0) as u16) {
                    self.gs.proj_vector = v;
                    self.gs.dual_vector = v;
                    self.compute_funcs();
                }
            }
            0x08 | 0x09 => {
                // SFVTL
                if let Some(v) = self.sxvtl(self.arg(1) as u16, self.arg(0) as u16) {
                    self.gs.free_vector = v;
                    self.compute_funcs();
                }
            }
            0x0A => {
                // SPVFS
                let y = self.arg(1) as i16 as i64;
                let x = self.arg(0) as i16 as i64;
                if let Some(v) = normalize(x, y) {
                    self.gs.proj_vector = v;
                }
                self.gs.dual_vector = self.gs.proj_vector;
                self.compute_funcs();
            }
            0x0B => {
                // SFVFS
                let y = self.arg(1) as i16 as i64;
                let x = self.arg(0) as i16 as i64;
                if let Some(v) = normalize(x, y) {
                    self.gs.free_vector = v;
                }
                self.compute_funcs();
            }
            0x0C => {
                let v = self.gs.proj_vector;
                self.set_arg(0, v.x as i64);
                self.set_arg(1, v.y as i64);
            }
            0x0D => {
                let v = self.gs.free_vector;
                self.set_arg(0, v.x as i64);
                self.set_arg(1, v.y as i64);
            }
            0x0E => {
                self.gs.free_vector = self.gs.proj_vector;
                self.compute_funcs();
            }
            0x0F => self.ins_isect(),
            0x10 => self.gs.rp0 = self.arg(0) as u16,
            0x11 => self.gs.rp1 = self.arg(0) as u16,
            0x12 => self.gs.rp2 = self.arg(0) as u16,
            0x13..=0x16 => self.ins_szp(op - 0x13),
            0x17 => {
                let n = self.arg(0);
                if n < 0 {
                    self.error = Some(Error::BadArgument);
                } else {
                    self.gs.loop_count = n.min(0xFFFF);
                }
            }
            0x18 => self.set_round(ROUND_TO_GRID, RoundFn::Grid),
            0x19 => self.set_round(ROUND_TO_HALF_GRID, RoundFn::HalfGrid),
            0x1A => self.gs.minimum_distance = self.arg(0),
            0x1B => self.ins_else(),
            0x1C => self.ins_jmpr(),
            0x1D => self.gs.control_value_cutin = self.arg(0),
            0x1E => self.gs.single_width_cutin = self.arg(0),
            0x1F => self.gs.single_width_value = mul_fix(self.arg(0), self.tt.scale),
            0x20 => self.set_arg(1, self.arg(0)),
            0x21 => {}
            0x22 => self.new_top = 0,
            0x23 => {
                let l = self.arg(0);
                self.set_arg(0, self.arg(1));
                self.set_arg(1, l);
            }
            0x24 => self.set_arg(0, self.top),
            0x25 => {
                // CINDEX
                let l = self.arg(0);
                if l <= 0 || l > self.args {
                    self.set_arg(0, 0);
                } else {
                    let a = self.args as usize;
                    self.stack[a] = self.stack[a - l as usize];
                }
            }
            0x26 => {
                // MINDEX
                let l = self.arg(0);
                if l > 0 && l <= self.args {
                    let a = self.args as usize;
                    let l = l as usize;
                    let k = self.stack[a - l];
                    self.stack.copy_within(a - l + 1..a, a - l);
                    self.stack[a - 1] = k;
                }
            }
            0x27 => self.ins_alignpts(),
            0x29 => self.ins_utp(),
            0x2A => self.ins_loopcall(),
            0x2B => self.ins_call(),
            0x2C => self.ins_fdef(),
            0x2D => self.ins_endf(),
            0x2E | 0x2F => self.ins_mdap(),
            0x30 | 0x31 => self.ins_iup(),
            0x32 | 0x33 => self.ins_shp(),
            0x34 | 0x35 => self.ins_shc(),
            0x36 | 0x37 => self.ins_shz(),
            0x38 => self.ins_shpix(),
            0x39 => self.ins_ip(),
            0x3A | 0x3B => self.ins_msirp(),
            0x3C => self.ins_alignrp(),
            0x3D => self.set_round(ROUND_TO_DOUBLE_GRID, RoundFn::DoubleGrid),
            0x3E | 0x3F => self.ins_miap(),
            0x40 | 0x41 => self.ins_npush(op == 0x41),
            0x42 => {
                // WS
                let i = self.arg(0) as u64;
                if i < self.storage.len() as u64 {
                    if self.ini_range == RANGE_GLYPH && self.glyf_storage.is_none() {
                        self.glyf_storage = Some(self.storage.clone());
                    }
                    let v = self.arg(1);
                    match &mut self.glyf_storage {
                        Some(s) => s[i as usize] = v,
                        None => self.storage[i as usize] = v,
                    }
                }
            }
            0x43 => {
                // RS
                let i = self.arg(0) as u64;
                let v = if i < self.storage.len() as u64 { self.storage_ref()[i as usize] } else { 0 };
                self.set_arg(0, v);
            }
            0x44 => {
                // WCVTP
                let i = self.arg(0) as u64;
                if i < self.cvt.len() as u64 {
                    self.modify_cvt_check();
                    let v = self.arg(1);
                    self.cvt_mut()[i as usize] = v;
                }
            }
            0x45 => {
                // RCVT
                let i = self.arg(0) as u64;
                let v = if i < self.cvt.len() as u64 { self.cvt_ref()[i as usize] } else { 0 };
                self.set_arg(0, v);
            }
            0x46 | 0x47 => {
                // GC
                let l = self.arg(0) as u64;
                let r = if l >= self.zn(self.zp2) as u64 {
                    0
                } else if op & 1 != 0 {
                    let v = self.zone(self.zp2).org[l as usize];
                    self.dual_project(v.x, v.y)
                } else {
                    let v = self.zone(self.zp2).cur[l as usize];
                    self.project(v.x, v.y)
                };
                self.set_arg(0, r);
            }
            0x48 => self.ins_scfs(),
            0x49 | 0x4A => self.ins_md(),
            0x4B => self.set_arg(0, self.tt.ppem),
            0x4C => self.set_arg(0, self.point_size),
            0x4D => self.gs.auto_flip = true,
            0x4E => self.gs.auto_flip = false,
            0x4F => self.error = Some(Error::DebugOpcode),
            0x50 => self.set_arg(0, (self.arg(0) < self.arg(1)) as i64),
            0x51 => self.set_arg(0, (self.arg(0) <= self.arg(1)) as i64),
            0x52 => self.set_arg(0, (self.arg(0) > self.arg(1)) as i64),
            0x53 => self.set_arg(0, (self.arg(0) >= self.arg(1)) as i64),
            0x54 => self.set_arg(0, (self.arg(0) == self.arg(1)) as i64),
            0x55 => self.set_arg(0, (self.arg(0) != self.arg(1)) as i64),
            0x56 => self.set_arg(0, (self.round(self.arg(0)) & 64 == 64) as i64),
            0x57 => self.set_arg(0, (self.round(self.arg(0)) & 64 == 0) as i64),
            0x58 => self.ins_if(),
            0x59 => {}
            0x5A => self.set_arg(0, (self.arg(0) != 0 && self.arg(1) != 0) as i64),
            0x5B => self.set_arg(0, (self.arg(0) != 0 || self.arg(1) != 0) as i64),
            0x5C => self.set_arg(0, (self.arg(0) == 0) as i64),
            0x5D | 0x71 | 0x72 => self.ins_deltap(),
            0x5E => self.gs.delta_base = self.arg(0) as u16,
            0x5F => {
                if self.arg(0) as u64 > 6 {
                    self.error = Some(Error::BadArgument);
                } else {
                    self.gs.delta_shift = self.arg(0) as u16;
                }
            }
            0x60 => self.set_arg(0, self.arg(0).wrapping_add(self.arg(1))),
            0x61 => self.set_arg(0, self.arg(0).wrapping_sub(self.arg(1))),
            0x62 => {
                if self.arg(1) == 0 {
                    self.error = Some(Error::DivideByZero);
                } else {
                    self.set_arg(0, mul_div_no_round(self.arg(0), 64, self.arg(1)));
                }
            }
            0x63 => self.set_arg(0, mul_div(self.arg(0), self.arg(1), 64)),
            0x64 => {
                if self.arg(0) < 0 {
                    self.set_arg(0, self.arg(0).wrapping_neg());
                }
            }
            0x65 => self.set_arg(0, self.arg(0).wrapping_neg()),
            0x66 => self.set_arg(0, pix_floor(self.arg(0))),
            0x67 => self.set_arg(0, pix_ceil(self.arg(0))),
            0x68..=0x6B => self.set_arg(0, self.round(self.arg(0))),
            0x6C..=0x6F => self.set_arg(0, round_none(self.arg(0))),
            0x70 => {
                // WCVTF: no copy on write
                let i = self.arg(0) as u64;
                if i < self.cvt.len() as u64 {
                    let v = mul_fix(self.arg(1), self.tt.scale);
                    self.cvt_mut()[i as usize] = v;
                }
            }
            0x73..=0x75 => self.ins_deltac(),
            0x76 => {
                self.set_super_round(0x4000, self.arg(0));
                self.set_round(ROUND_SUPER, RoundFn::Super);
            }
            0x77 => {
                self.set_super_round(0x2D41, self.arg(0));
                self.set_round(ROUND_SUPER_45, RoundFn::Super45);
            }
            0x78 => {
                if self.arg(1) != 0 {
                    self.ins_jmpr();
                }
            }
            0x79 => {
                if self.arg(1) == 0 {
                    self.ins_jmpr();
                }
            }
            0x7A => self.set_round(ROUND_OFF, RoundFn::Off),
            0x7C => self.set_round(ROUND_UP_TO_GRID, RoundFn::UpToGrid),
            0x7D => self.set_round(ROUND_DOWN_TO_GRID, RoundFn::DownToGrid),
            0x7E | 0x7F => {}
            0x80 => self.ins_flippt(),
            0x81 | 0x82 => self.ins_fliprg(op == 0x81),
            0x85 => self.ins_scanctrl(),
            0x86 | 0x87 => self.ins_sdpvtl(),
            0x88 => self.ins_getinfo(),
            0x89 => self.ins_idef(),
            0x8A => {
                let (a, b, c) = (self.arg(2), self.arg(1), self.arg(0));
                self.set_arg(2, c);
                self.set_arg(1, a);
                self.set_arg(0, b);
            }
            0x8B => {
                if self.arg(1) > self.arg(0) {
                    self.set_arg(0, self.arg(1));
                }
            }
            0x8C => {
                if self.arg(1) < self.arg(0) {
                    self.set_arg(0, self.arg(1));
                }
            }
            0x8D => {
                if self.arg(0) >= 0 {
                    self.gs.scan_type = (self.arg(0) & 0xFFFF) as i32;
                }
            }
            0x8E => self.ins_instctrl(),
            0xE0..=0xFF => self.ins_mirp(),
            0xC0..=0xDF => self.ins_mdrp(),
            0xB0..=0xBF => self.ins_push(op >= 0xB8),
            _ => self.ins_unknown(),
        }
    }

    fn set_round(&mut self, state: i32, f: RoundFn) {
        self.gs.round_state = state;
        self.round_fn = f;
    }

    /// `Ins_SxyTCA`
    fn ins_sxytca(&mut self) {
        let op = self.opcode;
        let aa = ((op & 1) as i16) << 14;
        let bb = aa ^ 0x4000;
        if op < 4 {
            self.gs.proj_vector = UnitVector { x: aa, y: bb };
            self.gs.dual_vector = UnitVector { x: aa, y: bb };
        }
        if op & 2 == 0 {
            self.gs.free_vector = UnitVector { x: aa, y: bb };
        }
        self.compute_funcs();
    }

    /// `Ins_SxVTL`
    fn sxvtl(&mut self, a1: u16, a2: u16) -> Option<UnitVector> {
        if a1 as usize >= self.zn(self.zp2) || a2 as usize >= self.zn(self.zp1) {
            return None;
        }
        let p1 = self.zone(self.zp1).cur[a2 as usize];
        let p2 = self.zone(self.zp2).cur[a1 as usize];
        let mut a = p1.x.wrapping_sub(p2.x);
        let mut b = p1.y.wrapping_sub(p2.y);
        let mut op = self.opcode;
        if a == 0 && b == 0 {
            a = 0x4000;
            op = 0;
        }
        if op & 1 != 0 {
            let c = b;
            b = a;
            a = c.wrapping_neg();
        }
        // (never a null vector here)
        normalize(a, b)
    }

    /// `Ins_SDPVTL`
    fn ins_sdpvtl(&mut self) {
        let p1 = self.arg(1) as u16 as usize;
        let p2 = self.arg(0) as u16 as usize;
        if p2 >= self.zn(self.zp1) || p1 >= self.zn(self.zp2) {
            return;
        }
        let mut op = self.opcode;
        let v1 = self.zone(self.zp1).org[p2];
        let v2 = self.zone(self.zp2).org[p1];
        let mut a = v1.x.wrapping_sub(v2.x);
        let mut b = v1.y.wrapping_sub(v2.y);
        if a == 0 && b == 0 {
            a = 0x4000;
            op = 0;
        }
        if op & 1 != 0 {
            let c = b;
            b = a;
            a = c.wrapping_neg();
        }
        if let Some(v) = normalize(a, b) {
            self.gs.dual_vector = v;
        }
        let v1 = self.zone(self.zp1).cur[p2];
        let v2 = self.zone(self.zp2).cur[p1];
        let mut a = v1.x.wrapping_sub(v2.x);
        let mut b = v1.y.wrapping_sub(v2.y);
        if a == 0 && b == 0 {
            a = 0x4000;
            op = 0;
        }
        if op & 1 != 0 {
            let c = b;
            b = a;
            a = c.wrapping_neg();
        }
        if let Some(v) = normalize(a, b) {
            self.gs.proj_vector = v;
        }
        self.compute_funcs();
    }

    /// `Ins_SZP0`, `Ins_SZP1`, `Ins_SZP2`, `Ins_SZPS`
    fn ins_szp(&mut self, which: u8) {
        let z = match self.arg(0) as i32 {
            0 => ZoneId::Twilight,
            1 => ZoneId::Pts,
            _ => return,
        };
        let g = self.arg(0) as u16;
        match which {
            0 => {
                self.zp0 = z;
                self.gs.gep0 = g;
            }
            1 => {
                self.zp1 = z;
                self.gs.gep1 = g;
            }
            2 => {
                self.zp2 = z;
                self.gs.gep2 = g;
            }
            _ => {
                self.zp0 = z;
                self.zp1 = z;
                self.zp2 = z;
                self.gs.gep0 = g;
                self.gs.gep1 = g;
                self.gs.gep2 = g;
            }
        }
    }

    /// `Ins_IF`
    fn ins_if(&mut self) {
        if self.arg(0) != 0 {
            return;
        }
        let mut n_ifs = 1;
        loop {
            if !self.skip_code() {
                return;
            }
            let out = match self.opcode {
                0x58 => {
                    n_ifs += 1;
                    false
                }
                0x1B => n_ifs == 1,
                0x59 => {
                    n_ifs -= 1;
                    n_ifs == 0
                }
                _ => false,
            };
            if out {
                return;
            }
        }
    }

    /// `Ins_ELSE`
    fn ins_else(&mut self) {
        let mut n_ifs = 1;
        loop {
            if !self.skip_code() {
                return;
            }
            match self.opcode {
                0x58 => n_ifs += 1,
                0x59 => n_ifs -= 1,
                _ => {}
            }
            if n_ifs == 0 {
                return;
            }
        }
    }

    /// `Ins_JMPR`
    fn ins_jmpr(&mut self) {
        let off = self.arg(0);
        if off == 0 && self.args == 0 {
            self.error = Some(Error::BadArgument);
            return;
        }
        self.ip = self.ip.wrapping_add(off);
        if self.ip < 0 || (self.call_top > 0 && self.ip > self.def_of(self.call_stack[self.call_top - 1]).end) {
            self.error = Some(Error::BadArgument);
            return;
        }
        self.length = 0;
        if off < 0 {
            self.neg_jump_counter += 1;
            if self.neg_jump_counter > self.neg_jump_counter_max {
                self.error = Some(Error::ExecutionTooLong);
            }
        }
    }

    fn def_of(&self, c: CallRec) -> DefRecord {
        if c.idef {
            self.idefs[c.def]
        } else {
            self.fdefs[c.def]
        }
    }

    /// `Ins_FDEF`
    fn ins_fdef(&mut self) {
        if self.ini_range == RANGE_GLYPH {
            self.error = Some(Error::DefInGlyfBytecode);
            return;
        }
        let n = self.arg(0) as u64;
        let idx = match self.fdefs[..self.num_fdefs].iter().position(|r| r.opc as u64 == n) {
            Some(i) => i,
            None => {
                if self.num_fdefs >= self.max_fdefs {
                    self.error = Some(Error::TooManyFunctionDefs);
                    return;
                }
                self.num_fdefs += 1;
                self.num_fdefs - 1
            }
        };
        if n > 0xFFFF {
            self.error = Some(Error::TooManyFunctionDefs);
            return;
        }
        let rec = &mut self.fdefs[idx];
        rec.range = self.cur_range;
        rec.opc = n as u32;
        rec.start = self.ip + 1;
        rec.active = true;
        if n as u32 > self.max_func {
            self.max_func = n as u32;
        }
        while self.skip_code() {
            match self.opcode {
                0x89 | 0x2C => {
                    self.error = Some(Error::NestedDefs);
                    return;
                }
                0x2D => {
                    self.fdefs[idx].end = self.ip;
                    return;
                }
                _ => {}
            }
        }
    }

    /// `Ins_IDEF`
    fn ins_idef(&mut self) {
        if self.ini_range == RANGE_GLYPH {
            self.error = Some(Error::DefInGlyfBytecode);
            return;
        }
        let n = self.arg(0);
        let idx = match self.idefs[..self.num_idefs].iter().position(|r| r.opc as u64 == n as u64) {
            Some(i) => i,
            None => {
                if self.num_idefs >= self.max_idefs {
                    self.error = Some(Error::TooManyInstructionDefs);
                    return;
                }
                self.num_idefs += 1;
                self.num_idefs - 1
            }
        };
        if !(0..=0xFF).contains(&n) {
            self.error = Some(Error::TooManyInstructionDefs);
            return;
        }
        let rec = &mut self.idefs[idx];
        rec.opc = n as u32;
        rec.start = self.ip + 1;
        rec.range = self.cur_range;
        rec.active = true;
        if n as u32 > self.max_ins {
            self.max_ins = n as u32;
        }
        while self.skip_code() {
            match self.opcode {
                0x89 | 0x2C => {
                    self.error = Some(Error::NestedDefs);
                    return;
                }
                0x2D => {
                    self.idefs[idx].end = self.ip;
                    return;
                }
                _ => {}
            }
        }
    }

    /// `Ins_ENDF`
    fn ins_endf(&mut self) {
        if self.call_top == 0 {
            self.error = Some(Error::EndfInExecStream);
            return;
        }
        self.call_top -= 1;
        let rec = &mut self.call_stack[self.call_top];
        rec.cur_count -= 1;
        let rec = *rec;
        if rec.cur_count > 0 {
            self.call_top += 1;
            self.ip = self.def_of(rec).start;
            self.length = 0;
        } else {
            self.goto_code_range(rec.caller_range, rec.caller_ip);
        }
    }

    /// The FDEF record of function `f` (`Ins_CALL`, `Ins_LOOPCALL`).
    fn find_fdef(&self, f: u64) -> Option<usize> {
        if f >= self.max_func as u64 + 1 || self.fdefs.is_empty() {
            return None;
        }
        let def = if self.max_func as usize + 1 != self.num_fdefs || self.fdefs[f as usize].opc as u64 != f {
            self.fdefs[..self.num_fdefs].iter().position(|d| d.opc as u64 == f)?
        } else {
            f as usize
        };
        self.fdefs[def].active.then_some(def)
    }

    /// `Ins_CALL`
    fn ins_call(&mut self) {
        let Some(def) = self.find_fdef(self.arg(0) as u64) else {
            self.error = Some(Error::InvalidReference);
            return;
        };
        if self.call_top >= CALL_SIZE {
            self.error = Some(Error::StackOverflow);
            return;
        }
        self.call_stack[self.call_top] =
            CallRec { caller_range: self.cur_range, caller_ip: self.ip + 1, cur_count: 1, idef: false, def };
        self.call_top += 1;
        let d = self.fdefs[def];
        self.goto_code_range(d.range, d.start);
    }

    /// `Ins_LOOPCALL`
    fn ins_loopcall(&mut self) {
        let Some(def) = self.find_fdef(self.arg(1) as u64) else {
            self.error = Some(Error::InvalidReference);
            return;
        };
        if self.call_top >= CALL_SIZE {
            self.error = Some(Error::StackOverflow);
            return;
        }
        let count = self.arg(0);
        if count > 0 {
            self.call_stack[self.call_top] = CallRec {
                caller_range: self.cur_range,
                caller_ip: self.ip + 1,
                cur_count: count as i32 as i64,
                idef: false,
                def,
            };
            self.call_top += 1;
            let d = self.fdefs[def];
            self.goto_code_range(d.range, d.start);
            self.loopcall_counter = self.loopcall_counter.wrapping_add(count as u64);
            if self.loopcall_counter > self.loopcall_counter_max {
                self.error = Some(Error::ExecutionTooLong);
            }
        }
    }

    /// `Ins_UNKNOWN`: an instruction defined by IDEF, if any.
    fn ins_unknown(&mut self) {
        let op = self.opcode;
        if let Some(def) = self.idefs[..self.num_idefs].iter().position(|d| d.opc as u8 == op && d.active) {
            if self.call_top >= CALL_SIZE {
                self.error = Some(Error::StackOverflow);
                return;
            }
            self.call_stack[self.call_top] =
                CallRec { caller_range: self.cur_range, caller_ip: self.ip + 1, cur_count: 1, idef: true, def };
            self.call_top += 1;
            let d = self.idefs[def];
            self.goto_code_range(d.range, d.start);
            return;
        }
        self.error = Some(Error::InvalidOpcode);
    }

    /// `Ins_NPUSHB`, `Ins_NPUSHW`
    fn ins_npush(&mut self, words: bool) {
        let mut ip = self.ip + 1;
        if ip >= self.code_size {
            self.error = Some(Error::CodeOverflow);
            return;
        }
        let l = self.code[ip as usize] as i64;
        let w = if words { 2 } else { 1 };
        if ip + w * l >= self.code_size {
            self.error = Some(Error::CodeOverflow);
            return;
        }
        if l as u64 >= (self.stack_size + 1 - self.top) as u64 {
            self.error = Some(Error::StackOverflow);
            return;
        }
        let a = self.args as usize;
        for k in 0..l as usize {
            if words {
                self.stack[a + k] = i16::from_be_bytes([self.code[ip as usize + 1], self.code[ip as usize + 2]]) as i64;
                ip += 2;
            } else {
                ip += 1;
                self.stack[a + k] = self.code[ip as usize] as i64;
            }
        }
        self.new_top += l;
        self.ip = ip;
    }

    /// `Ins_PUSHB`, `Ins_PUSHW`
    fn ins_push(&mut self, words: bool) {
        let mut ip = self.ip;
        let l = if words { self.opcode - 0xB8 + 1 } else { self.opcode - 0xB0 + 1 } as i64;
        let w = if words { 2 } else { 1 };
        if ip + w * l >= self.code_size {
            self.error = Some(Error::CodeOverflow);
            return;
        }
        if l as u64 >= (self.stack_size + 1 - self.top) as u64 {
            self.error = Some(Error::StackOverflow);
            return;
        }
        let a = self.args as usize;
        for k in 0..l as usize {
            if words {
                self.stack[a + k] = i16::from_be_bytes([self.code[ip as usize + 1], self.code[ip as usize + 2]]) as i64;
                ip += 2;
            } else {
                ip += 1;
                self.stack[a + k] = self.code[ip as usize] as i64;
            }
        }
        self.ip = ip;
    }

    /// `Ins_SCFS`
    fn ins_scfs(&mut self) {
        let l = self.arg(0) as u16 as usize;
        if l >= self.zn(self.zp2) {
            return;
        }
        let v = self.zone(self.zp2).cur[l];
        let k = self.project(v.x, v.y);
        self.func_move(self.zp2, l, self.arg(1).wrapping_sub(k));
        if self.gs.gep2 == 0 {
            let z = self.zone_mut(self.zp2);
            z.org[l] = z.cur[l];
        }
    }

    /// `Ins_MD`
    fn ins_md(&mut self) {
        let k = self.arg(1) as u16 as usize;
        let l = self.arg(0) as u16 as usize;
        let d = if l >= self.zn(self.zp0) || k >= self.zn(self.zp1) {
            0
        } else if self.opcode & 1 != 0 {
            self.project_diff(self.zone(self.zp0).cur[l], self.zone(self.zp1).cur[k])
        } else if self.gs.gep0 == 0 || self.gs.gep1 == 0 {
            self.dual_diff(self.zone(self.zp0).org[l], self.zone(self.zp1).org[k])
        } else {
            let v1 = self.zone(self.zp0).orus[l];
            let v2 = self.zone(self.zp1).orus[k];
            self.orus_dist(v1, v2)
        };
        self.set_arg(0, d);
    }

    /// The scaled dual projection of two original (font unit) points.
    fn orus_dist(&self, v1: Vector, v2: Vector) -> i64 {
        if self.metrics.x_scale == self.metrics.y_scale {
            mul_fix(self.dual_diff(v1, v2), self.metrics.x_scale)
        } else {
            let x = mul_fix(v1.x.wrapping_sub(v2.x), self.metrics.x_scale);
            let y = mul_fix(v1.y.wrapping_sub(v2.y), self.metrics.y_scale);
            self.dual_project(x, y)
        }
    }

    /// `Ins_INSTCTRL`
    fn ins_instctrl(&mut self) {
        let k = self.arg(1) as u64;
        let l = self.arg(0) as u64;
        if !(1..=3).contains(&k) {
            return;
        }
        let kf = 1u64 << (k - 1);
        if l != 0 && l != kf {
            return;
        }
        if self.ini_range == RANGE_CVT {
            self.gs.instruct_control &= !(kf as u8);
            self.gs.instruct_control |= l as u8;
        } else if self.ini_range == RANGE_GLYPH && k == 3 {
            self.backward_compatibility = ((l & 4) ^ 4) as u8;
        }
    }

    /// `Ins_SCANCTRL` (no rotation or stretching)
    fn ins_scanctrl(&mut self) {
        let v = self.arg(0);
        let a = (v & 0xFF) as i64;
        if a == 0xFF {
            self.gs.scan_control = true;
            return;
        } else if a == 0 {
            self.gs.scan_control = false;
            return;
        }
        if v & 0x100 != 0 && self.tt.ppem <= a {
            self.gs.scan_control = true;
        }
        if v & 0x800 != 0 && self.tt.ppem > a {
            self.gs.scan_control = false;
        }
    }

    /// `Ins_GETINFO` (v40, which never reports grayscale; no rotation,
    /// stretching or variations)
    fn ins_getinfo(&mut self) {
        let a = self.arg(0);
        let mut k = 0;
        if a & 1 != 0 {
            k = 40;
        }
        if self.mode != MODE_MONO {
            if a & 64 != 0 {
                k |= 1 << 13;
            }
            if a & 256 != 0 && self.mode == MODE_LCD_V {
                k |= 1 << 15;
            }
            if a & 1024 != 0 {
                k |= 1 << 17;
            }
            if a & 2048 != 0 {
                k |= 1 << 18;
            }
            if a & 4096 != 0 && self.mode != MODE_LCD && self.mode != MODE_LCD_V {
                k |= 1 << 19;
            }
        }
        self.set_arg(0, k);
    }

    /// `Ins_FLIPPT`
    fn ins_flippt(&mut self) {
        let mut lp = self.gs.loop_count;
        if self.new_top < lp {
            self.gs.loop_count = 1;
            return;
        }
        self.new_top -= lp;
        if self.backward_compatibility != 0x7 {
            let mut p = self.args as usize;
            while lp > 0 {
                lp -= 1;
                p -= 1;
                let point = self.stack[p] as u16 as usize;
                if point < self.pts.n_points {
                    self.pts.tags[point] ^= TAG_ON;
                }
            }
        }
        self.gs.loop_count = 1;
    }

    /// `Ins_FLIPRGON`, `Ins_FLIPRGOFF`
    fn ins_fliprg(&mut self, on: bool) {
        if self.backward_compatibility == 0x7 {
            return;
        }
        let k = self.arg(1) as u16 as usize;
        let l = self.arg(0) as u16 as usize;
        if k >= self.pts.n_points || l >= self.pts.n_points {
            return;
        }
        for i in l..=k {
            if on {
                self.pts.tags[i] |= TAG_ON;
            } else {
                self.pts.tags[i] &= !TAG_ON;
            }
        }
    }

    /// `Compute_Point_Displacement`: (dx, dy, reference zone, point).
    fn point_displacement(&mut self) -> Option<(i64, i64, ZoneId, usize)> {
        let (z, p) = if self.opcode & 1 != 0 { (self.zp0, self.gs.rp1) } else { (self.zp1, self.gs.rp2) };
        let p = p as usize;
        if p >= self.zn(z) {
            return None;
        }
        let zone = self.zone(z);
        let d = self.project_diff(zone.cur[p], zone.org[p]);
        Some((mul_fix(d, self.move_vector.0), mul_fix(d, self.move_vector.1), z, p))
    }

    /// `Move_Zp2_Point`
    fn move_zp2_point(&mut self, point: usize, dx: i64, dy: i64, touch: bool) {
        let fv = self.gs.free_vector;
        let bc = self.backward_compatibility;
        let zp2 = self.zp2;
        let zone = self.zone_mut(zp2);
        if fv.x != 0 {
            if bc == 0 {
                zone.cur[point].x = zone.cur[point].x.wrapping_add(dx);
            }
            if touch {
                zone.tags[point] |= TAG_TOUCH_X;
            }
        }
        if fv.y != 0 {
            if bc != 0x7 {
                zone.cur[point].y = zone.cur[point].y.wrapping_add(dy);
            }
            if touch {
                zone.tags[point] |= TAG_TOUCH_Y;
            }
        }
    }

    /// `Ins_SHP`
    fn ins_shp(&mut self) {
        let mut lp = self.gs.loop_count;
        if self.new_top < lp {
            self.gs.loop_count = 1;
            return;
        }
        self.new_top -= lp;
        let Some((dx, dy, _, _)) = self.point_displacement() else { return };
        let mut p = self.args as usize;
        while lp > 0 {
            lp -= 1;
            p -= 1;
            let point = self.stack[p] as u16 as usize;
            if point < self.zn(self.zp2) {
                self.move_zp2_point(point, dx, dy, true);
            }
        }
        self.gs.loop_count = 1;
    }

    /// `Ins_SHC`
    fn ins_shc(&mut self) {
        let contour = self.arg(0) as u16 as usize;
        let bounds = if self.gs.gep2 == 0 { 1 } else { self.zone(self.zp2).contours.len() };
        if contour >= bounds {
            return;
        }
        let Some((dx, dy, rz, refp)) = self.point_displacement() else { return };
        let zone = self.zone(self.zp2);
        let start = if contour == 0 {
            0
        } else {
            (zone.contours[contour - 1] as usize + 1).wrapping_sub(zone.first_point) & 0xFFFF
        };
        let limit = if self.gs.gep2 == 0 {
            self.zn(self.zp2)
        } else {
            (zone.contours[contour] as usize + 1).wrapping_sub(zone.first_point) & 0xFFFF
        };
        let limit = limit.min(self.zone(self.zp2).cur.len());
        for i in start..limit {
            if rz != self.zp2 || refp != i {
                self.move_zp2_point(i, dx, dy, true);
            }
        }
    }

    /// `Ins_SHZ`
    fn ins_shz(&mut self) {
        if self.arg(0) as u64 >= 2 {
            return;
        }
        let Some((dx, dy, rz, refp)) = self.point_displacement() else { return };
        let zone = self.zone(self.zp2);
        let limit = if self.gs.gep2 == 0 {
            self.zn(self.zp2)
        } else if self.gs.gep2 == 1 && !zone.contours.is_empty() {
            zone.contours[zone.contours.len() - 1] as usize + 1
        } else {
            0
        };
        let limit = limit.min(zone.cur.len());
        for i in 0..limit {
            if rz != self.zp2 || refp != i {
                self.move_zp2_point(i, dx, dy, false);
            }
        }
    }

    /// `Ins_SHPIX`
    fn ins_shpix(&mut self) {
        let mut lp = self.gs.loop_count;
        let in_twilight = self.gs.gep0 == 0 || self.gs.gep1 == 0 || self.gs.gep2 == 0;
        if self.new_top < lp {
            self.gs.loop_count = 1;
            return;
        }
        self.new_top -= lp;
        let fv = self.gs.free_vector;
        let dx = mul_fix14(self.arg(0), fv.x);
        let dy = mul_fix14(self.arg(0), fv.y);
        let mut p = self.args as usize;
        while lp > 0 {
            lp -= 1;
            p -= 1;
            let point = self.stack[p] as u16 as usize;
            if point >= self.zn(self.zp2) {
                continue;
            }
            let bc = self.backward_compatibility;
            if bc != 0 {
                let touched_y = self.zone(self.zp2).tags[point] & TAG_TOUCH_Y != 0;
                if in_twilight || (bc != 0x7 && ((self.is_composite && fv.y != 0) || touched_y)) {
                    self.move_zp2_point(point, 0, dy, true);
                }
            } else {
                self.move_zp2_point(point, dx, dy, true);
            }
        }
        self.gs.loop_count = 1;
    }

    /// `Ins_MSIRP`
    fn ins_msirp(&mut self) {
        let point = self.arg(0) as u16 as usize;
        let rp0 = self.gs.rp0 as usize;
        if point >= self.zn(self.zp1) || rp0 >= self.zn(self.zp0) {
            return;
        }
        if self.gs.gep1 == 0 {
            let o = self.zone(self.zp0).org[rp0];
            self.zone_mut(self.zp1).org[point] = o;
            self.func_move_orig(self.zp1, point, self.arg(1));
            let z = self.zone_mut(self.zp1);
            z.cur[point] = z.org[point];
        }
        let distance = self.project_diff(self.zone(self.zp1).cur[point], self.zone(self.zp0).cur[rp0]);
        self.func_move(self.zp1, point, self.arg(1).wrapping_sub(distance));
        self.gs.rp1 = self.gs.rp0;
        self.gs.rp2 = point as u16;
        if self.opcode & 1 != 0 {
            self.gs.rp0 = point as u16;
        }
    }

    /// `Ins_MDAP`
    fn ins_mdap(&mut self) {
        let point = self.arg(0) as u16 as usize;
        if point >= self.zn(self.zp0) {
            return;
        }
        let distance = if self.opcode & 1 != 0 {
            let v = self.zone(self.zp0).cur[point];
            let cur_dist = self.project(v.x, v.y);
            self.round(cur_dist).wrapping_sub(cur_dist)
        } else {
            0
        };
        self.func_move(self.zp0, point, distance);
        self.gs.rp0 = point as u16;
        self.gs.rp1 = point as u16;
    }

    /// `Ins_MIAP`
    fn ins_miap(&mut self) {
        let cvt_entry = self.arg(1) as u64;
        let point = self.arg(0) as u16 as usize;
        if point < self.zn(self.zp0) && cvt_entry < self.cvt.len() as u64 {
            let mut distance = self.cvt_ref()[cvt_entry as usize];
            if self.gs.gep0 == 0 {
                let fv = self.gs.free_vector;
                let z = self.zone_mut(self.zp0);
                z.org[point] = Vector { x: mul_fix14(distance, fv.x), y: mul_fix14(distance, fv.y) };
                z.cur[point] = z.org[point];
            }
            let v = self.zone(self.zp0).cur[point];
            let org_dist = self.project(v.x, v.y);
            if self.opcode & 1 != 0 {
                let delta = distance.wrapping_sub(org_dist).wrapping_abs();
                if delta > self.gs.control_value_cutin {
                    distance = org_dist;
                }
                distance = self.round(distance);
            }
            self.func_move(self.zp0, point, distance.wrapping_sub(org_dist));
        }
        self.gs.rp0 = point as u16;
        self.gs.rp1 = point as u16;
    }

    /// `Ins_MDRP`
    fn ins_mdrp(&mut self) {
        let point = self.arg(0) as u16 as usize;
        let rp0 = self.gs.rp0 as usize;
        if point < self.zn(self.zp1) && rp0 < self.zn(self.zp0) {
            let mut org_dist = if self.gs.gep0 == 0 || self.gs.gep1 == 0 {
                self.dual_diff(self.zone(self.zp1).org[point], self.zone(self.zp0).org[rp0])
            } else {
                self.orus_dist(self.zone(self.zp1).orus[point], self.zone(self.zp0).orus[rp0])
            };
            let g = &self.gs;
            if g.single_width_cutin > 0
                && org_dist < g.single_width_value.wrapping_add(g.single_width_cutin)
                && org_dist > g.single_width_value.wrapping_sub(g.single_width_cutin)
            {
                org_dist = if org_dist >= 0 { g.single_width_value } else { -g.single_width_value };
            }
            let mut distance = if self.opcode & 4 != 0 { self.round(org_dist) } else { round_none(org_dist) };
            if self.opcode & 8 != 0 {
                let md = self.gs.minimum_distance;
                if org_dist >= 0 {
                    if distance < md {
                        distance = md;
                    }
                } else if distance > md.wrapping_neg() {
                    distance = md.wrapping_neg();
                }
            }
            let org_dist = self.project_diff(self.zone(self.zp1).cur[point], self.zone(self.zp0).cur[rp0]);
            self.func_move(self.zp1, point, distance.wrapping_sub(org_dist));
        }
        self.gs.rp1 = self.gs.rp0;
        self.gs.rp2 = point as u16;
        if self.opcode & 16 != 0 {
            self.gs.rp0 = point as u16;
        }
    }

    /// `Ins_MIRP`
    fn ins_mirp(&mut self) {
        let point = self.arg(0) as u16 as usize;
        let cvt_entry = self.arg(1).wrapping_add(1) as u64;
        let rp0 = self.gs.rp0 as usize;
        if point < self.zn(self.zp1) && cvt_entry < self.cvt.len() as u64 + 1 && rp0 < self.zn(self.zp0) {
            let mut cvt_dist = if cvt_entry == 0 { 0 } else { self.cvt_ref()[cvt_entry as usize - 1] };
            let g = self.gs;
            if cvt_dist.wrapping_sub(g.single_width_value).wrapping_abs() < g.single_width_cutin {
                cvt_dist = if cvt_dist >= 0 { g.single_width_value } else { -g.single_width_value };
            }
            if g.gep1 == 0 {
                let o = self.zone(self.zp0).org[rp0];
                let fv = g.free_vector;
                let z = self.zone_mut(self.zp1);
                z.org[point] = Vector {
                    x: o.x.wrapping_add(mul_fix14(cvt_dist, fv.x)),
                    y: o.y.wrapping_add(mul_fix14(cvt_dist, fv.y)),
                };
                z.cur[point] = z.org[point];
            }
            let org_dist = self.dual_diff(self.zone(self.zp1).org[point], self.zone(self.zp0).org[rp0]);
            let cur_dist = self.project_diff(self.zone(self.zp1).cur[point], self.zone(self.zp0).cur[rp0]);
            if g.auto_flip && (org_dist ^ cvt_dist) < 0 {
                cvt_dist = cvt_dist.wrapping_neg();
            }
            let mut distance = if self.opcode & 4 != 0 {
                if g.gep0 == g.gep1 && cvt_dist.wrapping_sub(org_dist).wrapping_abs() > g.control_value_cutin {
                    cvt_dist = org_dist;
                }
                self.round(cvt_dist)
            } else {
                round_none(cvt_dist)
            };
            if self.opcode & 8 != 0 {
                let md = g.minimum_distance;
                if org_dist >= 0 {
                    if distance < md {
                        distance = md;
                    }
                } else if distance > md.wrapping_neg() {
                    distance = md.wrapping_neg();
                }
            }
            self.func_move(self.zp1, point, distance.wrapping_sub(cur_dist));
        }
        self.gs.rp1 = self.gs.rp0;
        self.gs.rp2 = point as u16;
        if self.opcode & 16 != 0 {
            self.gs.rp0 = point as u16;
        }
    }

    /// `Ins_ALIGNRP`
    fn ins_alignrp(&mut self) {
        let mut lp = self.gs.loop_count;
        if self.new_top < lp {
            self.gs.loop_count = 1;
            return;
        }
        self.new_top -= lp;
        let rp0 = self.gs.rp0 as usize;
        if rp0 < self.zn(self.zp0) {
            let mut p = self.args as usize;
            while lp > 0 {
                lp -= 1;
                p -= 1;
                let point = self.stack[p] as u16 as usize;
                if point < self.zn(self.zp1) {
                    let d = self.project_diff(self.zone(self.zp1).cur[point], self.zone(self.zp0).cur[rp0]);
                    self.func_move(self.zp1, point, d.wrapping_neg());
                }
            }
        }
        self.gs.loop_count = 1;
    }

    /// `Ins_ISECT`
    fn ins_isect(&mut self) {
        let point = self.arg(0) as u16 as usize;
        let a0 = self.arg(1) as u16 as usize;
        let a1 = self.arg(2) as u16 as usize;
        let b0 = self.arg(3) as u16 as usize;
        let b1 = self.arg(4) as u16 as usize;
        let (n0, n1, n2) = (self.zn(self.zp0), self.zn(self.zp1), self.zn(self.zp2));
        if b0 >= n0 || b1 >= n0 || a0 >= n1 || a1 >= n1 || point >= n2 {
            return;
        }
        let (pb0, pb1) = (self.zone(self.zp0).cur[b0], self.zone(self.zp0).cur[b1]);
        let (pa0, pa1) = (self.zone(self.zp1).cur[a0], self.zone(self.zp1).cur[a1]);
        let dbx = pb1.x.wrapping_sub(pb0.x);
        let dby = pb1.y.wrapping_sub(pb0.y);
        let dax = pa1.x.wrapping_sub(pa0.x);
        let day = pa1.y.wrapping_sub(pa0.y);
        let dx = pb0.x.wrapping_sub(pa0.x);
        let dy = pb0.y.wrapping_sub(pa0.y);
        let discriminant = mul_div(dax, dby.wrapping_neg(), 0x40).wrapping_add(mul_div(day, dbx, 0x40));
        let dotproduct = mul_div(dax, dbx, 0x40).wrapping_add(mul_div(day, dby, 0x40));
        let r = if 19i64.wrapping_mul(discriminant.wrapping_abs()) > dotproduct.wrapping_abs() {
            let val = mul_div(dx, dby.wrapping_neg(), 0x40).wrapping_add(mul_div(dy, dbx, 0x40));
            let rx = mul_div(val, dax, discriminant);
            let ry = mul_div(val, day, discriminant);
            Vector { x: pa0.x.wrapping_add(rx), y: pa0.y.wrapping_add(ry) }
        } else {
            Vector {
                x: pa0.x.wrapping_add(pa1.x).wrapping_add(pb0.x.wrapping_add(pb1.x)) / 4,
                y: pa0.y.wrapping_add(pa1.y).wrapping_add(pb0.y.wrapping_add(pb1.y)) / 4,
            }
        };
        let z = self.zone_mut(self.zp2);
        z.cur[point] = r;
        z.tags[point] |= TAG_TOUCH_BOTH;
    }

    /// `Ins_ALIGNPTS`
    fn ins_alignpts(&mut self) {
        let p1 = self.arg(0) as u16 as usize;
        let p2 = self.arg(1) as u16 as usize;
        if p1 >= self.zn(self.zp1) || p2 >= self.zn(self.zp0) {
            return;
        }
        let distance = self.project_diff(self.zone(self.zp0).cur[p2], self.zone(self.zp1).cur[p1]) / 2;
        self.func_move(self.zp1, p1, distance);
        self.func_move(self.zp0, p2, distance.wrapping_neg());
    }

    /// `Ins_IP`
    fn ins_ip(&mut self) {
        let mut lp = self.gs.loop_count;
        if self.new_top < lp {
            self.gs.loop_count = 1;
            return;
        }
        self.new_top -= lp;
        let rp1 = self.gs.rp1 as usize;
        if rp1 >= self.zn(self.zp0) {
            self.gs.loop_count = 1;
            return;
        }
        let twilight = self.gs.gep0 == 0 || self.gs.gep1 == 0 || self.gs.gep2 == 0;
        let z0 = self.zone(self.zp0);
        let orus_base = if twilight { z0.org[rp1] } else { z0.orus[rp1] };
        let cur_base = z0.cur[rp1];
        let rp2 = self.gs.rp2 as usize;
        let (old_range, cur_range) = if rp2 >= self.zn(self.zp1) {
            (0, 0)
        } else {
            let z1 = self.zone(self.zp1);
            let old = if twilight {
                self.dual_diff(z1.org[rp2], orus_base)
            } else if self.metrics.x_scale == self.metrics.y_scale {
                self.dual_diff(z1.orus[rp2], orus_base)
            } else {
                self.orus_dist(z1.orus[rp2], orus_base)
            };
            (old, self.project_diff(z1.cur[rp2], cur_base))
        };
        let mut p = self.args as usize;
        while lp > 0 {
            lp -= 1;
            p -= 1;
            let point = self.stack[p] as u32 as usize;
            if point >= self.zn(self.zp2) {
                continue;
            }
            let z2 = self.zone(self.zp2);
            let org_dist = if twilight {
                self.dual_diff(z2.org[point], orus_base)
            } else if self.metrics.x_scale == self.metrics.y_scale {
                self.dual_diff(z2.orus[point], orus_base)
            } else {
                self.orus_dist(z2.orus[point], orus_base)
            };
            let cur_dist = self.project_diff(z2.cur[point], cur_base);
            let new_dist = if org_dist != 0 {
                if old_range != 0 {
                    mul_div(org_dist, cur_range, old_range)
                } else {
                    org_dist
                }
            } else {
                0
            };
            self.func_move(self.zp2, point, new_dist.wrapping_sub(cur_dist));
        }
        self.gs.loop_count = 1;
    }

    /// `Ins_UTP`
    fn ins_utp(&mut self) {
        let point = self.arg(0) as u16 as usize;
        if point >= self.zn(self.zp0) {
            return;
        }
        let mut mask = 0xFFu8;
        if self.gs.free_vector.x != 0 {
            mask &= !TAG_TOUCH_X;
        }
        if self.gs.free_vector.y != 0 {
            mask &= !TAG_TOUCH_Y;
        }
        self.zone_mut(self.zp0).tags[point] &= mask;
    }

    /// `Ins_IUP`
    fn ins_iup(&mut self) {
        if self.backward_compatibility == 0x7 {
            return;
        } else if self.backward_compatibility != 0 {
            self.backward_compatibility |= 1 << (self.opcode & 1);
        }
        if self.pts.contours.is_empty() {
            return;
        }
        let x_axis = self.opcode & 1 != 0;
        let mask = if x_axis { TAG_TOUCH_X } else { TAG_TOUCH_Y };
        let n_points = self.pts.n_points;
        let first_pt = self.pts.first_point;
        let mut point: usize = 0;
        for contour in 0..self.pts.contours.len() {
            let mut end_point = (self.pts.contours[contour] as usize).wrapping_sub(first_pt) as u32 as usize;
            let first_point = point;
            if end_point >= n_points {
                end_point = n_points - 1;
            }
            while point <= end_point && self.pts.tags[point] & mask == 0 {
                point += 1;
            }
            if point <= end_point {
                let first_touched = point;
                let mut cur_touched = point;
                point += 1;
                while point <= end_point {
                    if self.pts.tags[point] & mask != 0 {
                        iup_interpolate(&mut self.pts, x_axis, cur_touched + 1, point - 1, cur_touched, point);
                        cur_touched = point;
                    }
                    point += 1;
                }
                if cur_touched == first_touched {
                    iup_shift(&mut self.pts, x_axis, first_point, end_point, cur_touched);
                } else {
                    iup_interpolate(
                        &mut self.pts,
                        x_axis,
                        (cur_touched + 1) & 0xFFFF,
                        end_point,
                        cur_touched,
                        first_touched,
                    );
                    if first_touched > 0 {
                        iup_interpolate(&mut self.pts, x_axis, first_point, first_touched - 1, cur_touched, first_touched);
                    }
                }
            }
        }
    }

    /// `Ins_DELTAP`
    fn ins_deltap(&mut self) {
        let mut nump = self.arg(0);
        if nump < 0 || nump > self.new_top / 2 {
            nump = self.new_top / 2;
        }
        self.new_top -= 2 * nump;
        let mut p = self.tt.ppem - self.gs.delta_base as i64;
        match self.opcode {
            0x71 => p -= 16,
            0x72 => p -= 32,
            _ => {}
        }
        if p & !0xF != 0 {
            return;
        }
        p <<= 4;
        let f = 1i64 << (6 - self.gs.delta_shift as i64);
        let mut sp = self.args as usize;
        while nump > 0 {
            nump -= 1;
            sp -= 1;
            let a = self.stack[sp] as u16 as usize;
            sp -= 1;
            let mut b = self.stack[sp];
            if a >= self.zn(self.zp0) {
                continue;
            }
            if b & 0xF0 == p {
                b = (b & 0xF) - 8;
                if b >= 0 {
                    b += 1;
                }
                b *= f;
                let bc = self.backward_compatibility;
                if bc != 0 {
                    let touched_y = self.zone(self.zp0).tags[a] & TAG_TOUCH_Y != 0;
                    if bc != 0x7 && ((self.is_composite && self.gs.free_vector.y != 0) || touched_y) {
                        self.func_move(self.zp0, a, b);
                    }
                } else {
                    self.func_move(self.zp0, a, b);
                }
            }
        }
    }

    /// `Ins_DELTAC`
    fn ins_deltac(&mut self) {
        let mut nump = self.arg(0);
        if nump < 0 || nump > self.new_top / 2 {
            nump = self.new_top / 2;
        }
        self.new_top -= 2 * nump;
        let mut p = self.tt.ppem - self.gs.delta_base as i64;
        match self.opcode {
            0x74 => p -= 16,
            0x75 => p -= 32,
            _ => {}
        }
        if p & !0xF != 0 {
            return;
        }
        p <<= 4;
        let f = 1i64 << (6 - self.gs.delta_shift as i64);
        let mut sp = self.args as usize;
        while nump > 0 {
            nump -= 1;
            sp -= 1;
            let a = self.stack[sp] as u64;
            sp -= 1;
            let mut b = self.stack[sp];
            if a >= self.cvt.len() as u64 {
                continue;
            }
            if b & 0xF0 == p {
                b = (b & 0xF) - 8;
                if b >= 0 {
                    b += 1;
                }
                b *= f;
                self.modify_cvt_check();
                let c = self.cvt_mut();
                c[a as usize] = c[a as usize].wrapping_add(b);
            }
        }
    }
}

#[inline]
fn axis_of(v: UnitVector) -> Axis {
    if v.x == 0x4000 {
        Axis::X
    } else if v.y == 0x4000 {
        Axis::Y
    } else {
        Axis::Any
    }
}

/// `Round_None`
#[inline]
fn round_none(d: i64) -> i64 {
    if d >= 0 {
        d.max(0)
    } else {
        d.min(0)
    }
}

#[inline]
fn comp(v: &Vector, x_axis: bool) -> i64 {
    if x_axis {
        v.x
    } else {
        v.y
    }
}

#[inline]
fn comp_mut(v: &mut Vector, x_axis: bool) -> &mut i64 {
    if x_axis {
        &mut v.x
    } else {
        &mut v.y
    }
}

/// `iup_worker_shift_`
fn iup_shift(z: &mut Zone, x_axis: bool, p1: usize, p2: usize, p: usize) {
    let dx = comp(&z.cur[p], x_axis).wrapping_sub(comp(&z.org[p], x_axis));
    if dx != 0 {
        for i in (p1..p).chain(p + 1..=p2) {
            let c = comp_mut(&mut z.cur[i], x_axis);
            *c = c.wrapping_add(dx);
        }
    }
}

/// `iup_worker_interpolate_`
fn iup_interpolate(z: &mut Zone, x_axis: bool, p1: usize, p2: usize, mut ref1: usize, mut ref2: usize) {
    if p1 > p2 {
        return;
    }
    if ref1 >= z.n_points || ref2 >= z.n_points {
        return;
    }
    let mut orus1 = comp(&z.orus[ref1], x_axis);
    let mut orus2 = comp(&z.orus[ref2], x_axis);
    if orus1 > orus2 {
        std::mem::swap(&mut orus1, &mut orus2);
        std::mem::swap(&mut ref1, &mut ref2);
    }
    let org1 = comp(&z.org[ref1], x_axis);
    let org2 = comp(&z.org[ref2], x_axis);
    let cur1 = comp(&z.cur[ref1], x_axis);
    let cur2 = comp(&z.cur[ref2], x_axis);
    let delta1 = cur1.wrapping_sub(org1);
    let delta2 = cur2.wrapping_sub(org2);
    if cur1 == cur2 || orus1 == orus2 {
        for i in p1..=p2 {
            let mut x = comp(&z.org[i], x_axis);
            if x <= org1 {
                x = x.wrapping_add(delta1);
            } else if x >= org2 {
                x = x.wrapping_add(delta2);
            } else {
                x = cur1;
            }
            *comp_mut(&mut z.cur[i], x_axis) = x;
        }
    } else {
        let mut scale = None;
        for i in p1..=p2 {
            let mut x = comp(&z.org[i], x_axis);
            if x <= org1 {
                x = x.wrapping_add(delta1);
            } else if x >= org2 {
                x = x.wrapping_add(delta2);
            } else {
                let s = *scale.get_or_insert_with(|| div_fix(cur2.wrapping_sub(cur1), orus2.wrapping_sub(orus1)));
                x = cur1.wrapping_add(mul_fix(comp(&z.orus[i], x_axis).wrapping_sub(orus1), s));
            }
            *comp_mut(&mut z.cur[i], x_axis) = x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_len_matches_freetype() {
        // values from FT_Vector_NormLen
        assert_eq!(vector_norm_len(0, 5), (0, 0x10000));
        assert_eq!(vector_norm_len(-7, 0), (-0x10000, 0));
        let (x, y) = vector_norm_len(3 * 64, 4 * 64);
        assert!((x - 39322).abs() <= 1 && (y - 52429).abs() <= 1, "{x} {y}");
    }

    #[test]
    fn super_round_parameters() {
        let mut e = Exec::new(&MaxProfile::default(), 0, 1);
        e.set_super_round(0x4000, 0x48);
        assert_eq!((e.period, e.phase, e.threshold), (64, 0, 32));
    }
}
