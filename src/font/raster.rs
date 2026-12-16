//! Port of FreeType 2.14's monochrome rasterizer (`src/raster/ftraster.c`),
//! which `FT_Render_Glyph(FT_RENDER_MODE_MONO)` uses, producing
//! bit-identical bitmaps, with the bitmap box `ft_glyphslot_preset_bitmap`
//! gives that mode.
//!
//! The render pool is simulated with FreeType's sizes (16384 bytes of C
//! `long`s, profile records included), so a glyph too large for it is
//! split into the same bands.
//!
//! Portions of this file are derived from FreeType:
//! Copyright (C) 1996-2025 by David Turner, Robert Wilhelm, and Werner Lemberg.
//! Used under the FreeType License (FTL).

use super::outline::{BBox, Outline};

/// `sizeof(Long)` of the C compiler FreeType is built with (LLP64 on Windows).
const LONG_BYTES: usize = if cfg!(windows) || usize::BITS == 32 { 4 } else { 8 };
/// `FT_MAX_BLACK_POOL`: the render pool (`FT_RENDER_POOL_SIZE`, 16384 bytes)
/// in Longs.
const POOL: usize = 16384 / LONG_BYTES;

/// `offsetof(TProfile, x)` in Longs: a profile record before its scanline
/// intersections (two pointers, three ints and a ushort, then `X`).
const PROFILE_LONGS: usize = {
    let ptr = std::mem::size_of::<usize>();
    let after_flags = 2 * ptr + 3 * 4 + 2;
    let x = after_flags.div_ceil(LONG_BYTES) * LONG_BYTES;
    (x + LONG_BYTES) / LONG_BYTES
};

const NIL: usize = usize::MAX;

// `flags` bits of a profile (bits 0-2: drop-out mode)
const FLOW_UP: u16 = 0x08;
const OVERSHOOT_TOP: u16 = 0x10;
const OVERSHOOT_BOTTOM: u16 = 0x20;
const DROPOUT: u16 = 0x40;

/// `FT_OUTLINE_*` flags the rasterizer reads.
pub const OUTLINE_IGNORE_DROPOUTS: u32 = 0x8;
pub const OUTLINE_SMART_DROPOUTS: u32 = 0x10;
pub const OUTLINE_INCLUDE_STUBS: u32 = 0x20;
pub const OUTLINE_HIGH_PRECISION: u32 = 0x100;
pub const OUTLINE_SINGLE_PASS: u32 = 0x200;

/// Pixel_Bits: fractional bits of the input coordinates.
const PIXEL_BITS: i32 = 6;
/// MaxBezier: the Bezier stacks hold `degree * MAX_BEZIER + 1` points (with
/// room to spare here: FreeType does not check them).
const MAX_BEZIER: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterError {
    InvalidOutline,
    Overflow,
    NegativeHeight,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Unknown,
    Ascending,
    Descending,
}

/// A `TProfile` record; its intersections follow it in the pool.
#[derive(Clone, Copy)]
struct Profile {
    link: usize,
    next: usize,
    offset: i32,
    height: i32,
    start: i32,
    flags: u16,
    x: i64,
}

const BLANK: Profile = Profile { link: NIL, next: NIL, offset: 0, height: 0, start: 0, flags: 0, x: 0 };

/// Where a profile list link lives: a list head or a profile's `link`.
#[derive(Clone, Copy)]
enum Slot {
    Head(usize),
    Link(usize),
}

struct Worker<'a> {
    precision_bits: i32,
    precision: i64,
    precision_half: i64,
    precision_scale: i64,
    precision_step: i64,

    /// the render pool: profile intersections from the bottom, y-turns from
    /// the top
    pool: &'a mut [i64],
    /// the profile records, by the pool index where each starts
    profs: &'a mut [Profile],
    max_buff: usize,
    top: usize,

    drop_out_control: u16,

    last_x: i64,
    last_y: i64,
    min_y: i64,
    max_y: i64,

    num_profs: u16,
    num_turns: i32,

    c_profile: usize,
    f_profile: usize,
    g_profile: usize,

    state: State,

    outline: &'a Outline,
    flags: u32,

    b_top: i32,
    b_right: i32,
    b_pitch: i32,
    /// the target bitmap (`pitch` bytes per row, the top row first)
    bits: &'a mut [u8],
    /// byte index of the bottom row
    b_origin: isize,
    /// byte index of the current row (vertical sweep)
    b_line: isize,
    horizontal: bool,
}

impl<'a> Worker<'a> {
    #[inline(always)]
    fn floor(&self, x: i64) -> i64 {
        x & -self.precision
    }
    #[inline(always)]
    fn ceiling(&self, x: i64) -> i64 {
        (x + self.precision - 1) & -self.precision
    }
    #[inline(always)]
    fn trunc(&self, x: i64) -> i64 {
        x >> self.precision_bits
    }
    #[inline(always)]
    fn frac(&self, x: i64) -> i64 {
        x & (self.precision - 1)
    }
    /// scale and shift the grid to pixel centers
    #[inline(always)]
    fn scaled(&self, x: i64) -> i64 {
        x * self.precision_scale - self.precision_half
    }
    #[inline(always)]
    fn is_bottom_overshoot(&self, x: i64) -> bool {
        self.ceiling(x) - x >= self.precision_half
    }
    #[inline(always)]
    fn is_top_overshoot(&self, x: i64) -> bool {
        x - self.floor(x) >= self.precision_half
    }
    /// Smart drop-out rounding to the pixel closer to the span ends.
    #[inline(always)]
    fn smart(&self, p: i64, q: i64) -> i64 {
        self.floor((p + q + self.precision * 63 / 64) >> 1)
    }

    fn set_high_precision(&mut self, high: bool) {
        if high && self.b_top + self.b_right < 256 {
            self.precision_bits = 12;
            self.precision_step = 256;
        } else {
            self.precision_bits = 6;
            self.precision_step = 32;
        }
        self.precision = 1 << self.precision_bits;
        self.precision_half = self.precision >> 1;
        self.precision_scale = self.precision >> PIXEL_BITS;
    }

    /// `Insert_Y_Turns`: insert a salient into the sorted list at the top of
    /// the render pool.
    fn insert_y_turns(&mut self, mut y: i32, top: i32) -> Result<(), RasterError> {
        let mut n = self.num_turns as isize;
        let yt = self.max_buff as isize;
        let at = |n: isize| (yt + n) as usize;

        // update top value
        if n == 0 || top as i64 > self.pool[at(n)] {
            self.pool[at(n)] = top as i64;
        }
        // look for first y value that is <=
        loop {
            let t = n;
            n -= 1;
            if t == 0 || (y as i64) >= self.pool[at(n)] {
                break;
            }
        }
        // if it is <, simply insert it, ignore if ==
        if n < 0 || y as i64 > self.pool[at(n)] {
            self.max_buff -= 1;
            if self.max_buff <= self.top {
                return Err(RasterError::Overflow);
            }
            loop {
                let y2 = self.pool[at(n)] as i32;
                self.pool[at(n)] = y as i64;
                y = y2;
                let t = n;
                n -= 1;
                if t < 0 {
                    break;
                }
            }
            self.num_turns += 1;
        }
        Ok(())
    }

    /// `New_Profile`: create a new profile in the render pool.
    fn new_profile(&mut self, state: State) -> Result<(), RasterError> {
        if self.c_profile == NIL || self.profs[self.c_profile].height != 0 {
            self.c_profile = self.top;
            self.top += PROFILE_LONGS;
            if self.top >= self.max_buff {
                return Err(RasterError::Overflow);
            }
            self.profs[self.c_profile].height = 0;
        }
        let mut flags = self.drop_out_control;
        let e = match state {
            State::Ascending => {
                flags |= FLOW_UP;
                if self.is_bottom_overshoot(self.last_y) {
                    flags |= OVERSHOOT_BOTTOM;
                }
                self.ceiling(self.last_y)
            }
            State::Descending => {
                if self.is_top_overshoot(self.last_y) {
                    flags |= OVERSHOOT_TOP;
                }
                self.floor(self.last_y)
            }
            State::Unknown => return Err(RasterError::InvalidOutline),
        };
        let e = e.min(self.max_y).max(self.min_y);
        let p = &mut self.profs[self.c_profile];
        p.flags = flags;
        p.start = (e >> self.precision_bits) as i32;
        if self.last_y == e {
            self.pool[self.top] = self.last_x;
            self.top += 1;
        }
        self.state = state;
        Ok(())
    }

    /// `End_Profile`: finalize the current profile and record its y-turns.
    fn end_profile(&mut self) -> Result<(), RasterError> {
        let pi = self.c_profile;
        let xs = pi + PROFILE_LONGS;
        let h = self.top as isize - xs as isize;
        if h < 0 {
            return Err(RasterError::NegativeHeight);
        }
        if h > 0 {
            let h = h as i32;
            let top_overshoot = self.is_top_overshoot(self.last_y);
            let bottom_overshoot = self.is_bottom_overshoot(self.last_y);
            let mut p = self.profs[pi];
            p.height = h;
            let (bottom, top);
            if p.flags & FLOW_UP != 0 {
                if top_overshoot {
                    p.flags |= OVERSHOOT_TOP;
                }
                bottom = p.start;
                top = bottom + h;
                p.offset = 0;
                p.x = self.pool[xs];
            } else {
                if bottom_overshoot {
                    p.flags |= OVERSHOOT_BOTTOM;
                }
                top = p.start + 1;
                bottom = top - h;
                p.start = bottom;
                p.offset = h - 1;
                p.x = self.pool[xs + h as usize - 1];
            }
            self.profs[pi] = p;
            self.insert_y_turns(bottom, top)?;
            if self.g_profile == NIL {
                self.g_profile = pi;
            }
            // preliminary values to be finalized
            self.profs[pi].next = self.g_profile;
            self.profs[pi].link = self.top;
            self.num_profs = self.num_profs.wrapping_add(1);
        }
        Ok(())
    }

    /// `Finalize_Profile_Table`: adjust all links in the profiles list.
    fn finalize_profile_table(&mut self) {
        let mut n = self.num_profs;
        let mut p = self.f_profile;
        loop {
            n = n.wrapping_sub(1);
            if n == 0 {
                break;
            }
            let q = self.profs[p].link;
            // fix the contour loop
            if self.profs[q].next == self.profs[p].next {
                self.profs[p].next = q;
            }
            p = q;
        }
        self.profs[p].link = NIL;
    }

    /// `Line_Up`: the x-coordinates of an ascending line segment.
    fn line_up(&mut self, mut x1: i64, y1: i64, x2: i64, y2: i64, miny: i64, maxy: i64) -> Result<(), RasterError> {
        if y2 < miny || y1 > maxy {
            return Ok(());
        }
        let e2 = if y2 > maxy { maxy } else { self.floor(y2) };
        let mut e = if y1 < miny { miny } else { self.ceiling(y1) };
        if y1 == e {
            e += self.precision;
        }
        if e2 < e {
            return Ok(());
        }
        let mut size = self.trunc(e2 - e) as i32 + 1;
        let mut top = self.top;
        if top as i64 + size as i64 >= self.max_buff as i64 {
            return Err(RasterError::Overflow);
        }
        let mut dx = x2 - x1;
        let dy = y2 - y1;
        if dx == 0 {
            loop {
                self.pool[top] = x1;
                top += 1;
                size -= 1;
                if size == 0 {
                    break;
                }
            }
            self.top = top;
            return Ok(());
        }
        let mut ix = (e - y1) * dx / dy;
        x1 += ix;
        self.pool[top] = x1;
        top += 1;
        size -= 1;
        if size != 0 {
            let mut ax = dx * (e - y1) - dy * ix; // remainder
            ix = self.precision * dx / dy;
            let mut rx = dx * self.precision - dy * ix; // remainder
            dx = 1;
            if x2 < x1 {
                ax = -ax;
                rx = -rx;
                dx = -dx;
            }
            loop {
                x1 += ix;
                ax += rx;
                if ax >= dy {
                    ax -= dy;
                    x1 += dx;
                }
                self.pool[top] = x1;
                top += 1;
                size -= 1;
                if size == 0 {
                    break;
                }
            }
        }
        self.top = top;
        Ok(())
    }

    fn line_down(&mut self, x1: i64, y1: i64, x2: i64, y2: i64, miny: i64, maxy: i64) -> Result<(), RasterError> {
        self.line_up(x1, -y1, x2, -y2, -maxy, -miny)
    }

    /// `Bezier_Up`: the x-coordinates of an ascending Bezier arc of *degree*
    /// at `arcs[arc..]` (its start at `arc + degree`).
    fn bezier_up(&mut self, degree: usize, arcs: &mut [(i64, i64)], arc0: usize, miny: i64, maxy: i64) -> Result<(), RasterError> {
        let y1 = arcs[arc0 + degree].1;
        let y2 = arcs[arc0].1;
        if y2 < miny || y1 > maxy {
            return Ok(());
        }
        let e2 = if y2 > maxy { maxy } else { self.floor(y2) };
        let mut e = if y1 < miny { miny } else { self.ceiling(y1) };
        if y1 == e {
            e += self.precision;
        }
        if e2 < e {
            return Ok(());
        }
        let mut top = self.top;
        if top as i64 + self.trunc(e2 - e) + 1 >= self.max_buff as i64 {
            return Err(RasterError::Overflow);
        }
        let mut arc = arc0 as isize;
        loop {
            if arc < 0 {
                // (FreeType would read below its Bezier stack: never happens)
                break;
            }
            let a = arc as usize;
            let (x2, y2) = arcs[a];
            if y2 > e {
                let dy = y2 - arcs[a + degree].1;
                let dx = x2 - arcs[a + degree].0;
                // split condition should be invariant of direction
                if dy > self.precision_step || dx > self.precision_step || -dx > self.precision_step {
                    if a + 3 * degree >= arcs.len() {
                        // (FreeType's Bezier stack would overflow)
                        return Err(RasterError::InvalidOutline);
                    }
                    if degree == 2 {
                        split_conic(arcs, a);
                    } else {
                        split_cubic(arcs, a);
                    }
                    arc += degree as isize;
                } else {
                    self.pool[top] = x2 - (y2 - e) * dx / dy;
                    top += 1;
                    e += self.precision;
                    arc -= degree as isize;
                }
            } else {
                if y2 == e {
                    self.pool[top] = x2;
                    top += 1;
                    e += self.precision;
                }
                arc -= degree as isize;
            }
            if e > e2 {
                break;
            }
        }
        self.top = top;
        Ok(())
    }

    fn bezier_down(&mut self, degree: usize, arcs: &mut [(i64, i64)], arc: usize, miny: i64, maxy: i64) -> Result<(), RasterError> {
        for p in &mut arcs[arc..=arc + degree] {
            p.1 = -p.1;
        }
        let result = self.bezier_up(degree, arcs, arc, -maxy, -miny);
        arcs[arc].1 = -arcs[arc].1;
        result
    }

    /// Finalize the current profile if any and start one in *state*, if the
    /// direction changes.
    fn set_state(&mut self, state: State) -> Result<(), RasterError> {
        if self.state != state {
            if self.state != State::Unknown {
                self.end_profile()?;
            }
            self.new_profile(state)?;
        }
        Ok(())
    }

    /// `Line_To`: inject a new line segment and adjust the profiles list.
    fn line_to(&mut self, x: i64, y: i64) -> Result<(), RasterError> {
        if y != self.last_y {
            let state = if self.last_y < y { State::Ascending } else { State::Descending };
            self.set_state(state)?;
            if state == State::Ascending {
                self.line_up(self.last_x, self.last_y, x, y, self.min_y, self.max_y)?;
            } else {
                self.line_down(self.last_x, self.last_y, x, y, self.min_y, self.max_y)?;
            }
        }
        self.last_x = x;
        self.last_y = y;
        Ok(())
    }

    /// `Conic_To`: inject a new conic arc and adjust the profile list.
    fn conic_to(&mut self, cx: i64, cy: i64, x: i64, y: i64) -> Result<(), RasterError> {
        let mut arcs = [(0i64, 0i64); 4 * MAX_BEZIER + 1];
        let mut arc = 0usize;
        arcs[2] = (self.last_x, self.last_y);
        arcs[1] = (cx, cy);
        arcs[0] = (x, y);
        loop {
            let y1 = arcs[arc + 2].1;
            let y2 = arcs[arc + 1].1;
            let y3 = arcs[arc].1;
            let x3 = arcs[arc].0;
            // first, categorize the Bezier arc
            let (ymin, ymax) = if y1 <= y3 { (y1, y3) } else { (y3, y1) };
            if y2 < self.floor(ymin) || y2 > self.ceiling(ymax) {
                // this arc has no given direction, split it!
                if arc + 6 >= arcs.len() {
                    // (FreeType's Bezier stack would overflow)
                    return Err(RasterError::InvalidOutline);
                }
                split_conic(&mut arcs, arc);
                arc += 2;
                continue;
            } else if y1 != y3 {
                // the arc is y-monotonous, either ascending or descending
                let state = if y1 < y3 { State::Ascending } else { State::Descending };
                self.set_state(state)?;
                if state == State::Ascending {
                    self.bezier_up(2, &mut arcs, arc, self.min_y, self.max_y)?;
                } else {
                    self.bezier_down(2, &mut arcs, arc, self.min_y, self.max_y)?;
                }
            }
            self.last_x = x3;
            self.last_y = y3;
            if arc == 0 {
                break;
            }
            arc -= 2;
        }
        Ok(())
    }

    /// `Cubic_To`: inject a new cubic arc and adjust the profile list.
    fn cubic_to(&mut self, cx1: i64, cy1: i64, cx2: i64, cy2: i64, x: i64, y: i64) -> Result<(), RasterError> {
        let mut arcs = [(0i64, 0i64); 6 * MAX_BEZIER + 1];
        let mut arc = 0usize;
        arcs[3] = (self.last_x, self.last_y);
        arcs[2] = (cx1, cy1);
        arcs[1] = (cx2, cy2);
        arcs[0] = (x, y);
        loop {
            let y1 = arcs[arc + 3].1;
            let y2 = arcs[arc + 2].1;
            let y3 = arcs[arc + 1].1;
            let y4 = arcs[arc].1;
            let x4 = arcs[arc].0;
            // first, categorize the Bezier arc
            let (ymin1, ymax1) = if y1 <= y4 { (y1, y4) } else { (y4, y1) };
            let (ymin2, ymax2) = if y2 <= y3 { (y2, y3) } else { (y3, y2) };
            if ymin2 < self.floor(ymin1) || ymax2 > self.ceiling(ymax1) {
                // this arc has no given direction, split it!
                if arc + 9 >= arcs.len() {
                    // (FreeType's Bezier stack would overflow)
                    return Err(RasterError::InvalidOutline);
                }
                split_cubic(&mut arcs, arc);
                arc += 3;
                continue;
            } else if y1 != y4 {
                let state = if y1 < y4 { State::Ascending } else { State::Descending };
                self.set_state(state)?;
                if state == State::Ascending {
                    self.bezier_up(3, &mut arcs, arc, self.min_y, self.max_y)?;
                } else {
                    self.bezier_down(3, &mut arcs, arc, self.min_y, self.max_y)?;
                }
            }
            self.last_x = x4;
            self.last_y = y4;
            if arc == 0 {
                break;
            }
            arc -= 3;
        }
        Ok(())
    }

    /// The scaled (and, if *flipped*, transposed) point *i*.
    #[inline(always)]
    fn point(&self, i: usize, flipped: bool) -> (i64, i64) {
        let (x, y) = self.outline.points[i];
        let (x, y) = (self.scaled(x), self.scaled(y));
        if flipped {
            (y, x)
        } else {
            (x, y)
        }
    }

    /// `Decompose_Curve`: emit the segments and arcs of the contour of
    /// points *first* to *last*.
    fn decompose_curve(&mut self, first: usize, last: usize, flipped: bool) -> Result<(), RasterError> {
        let outline = self.outline;
        let tags = &outline.tags;
        let tag_of = |i: usize| tags[i] & 3;

        let mut limit = last as isize;
        let mut v_start = self.point(first, flipped);
        let v_last = self.point(last, flipped);

        // set scan mode if necessary
        if tags[first] & 4 != 0 {
            self.drop_out_control = (tags[first] >> 5) as u16;
        }
        let tag = tag_of(first);
        // a contour cannot start with a cubic control point!
        if tag == 2 {
            return Err(RasterError::InvalidOutline);
        }
        let mut point = first as isize;
        // check first point to determine origin
        if tag == 0 {
            // first point is conic control.  Yes, this happens.
            if tag_of(last) == 1 {
                // start at last point if it is on the curve
                v_start = v_last;
                limit -= 1;
            } else {
                // if both first and last points are conic, start at their
                // middle
                v_start = ((v_start.0 + v_last.0) / 2, (v_start.1 + v_last.1) / 2);
            }
            point -= 1;
        }
        self.last_x = v_start.0;
        self.last_y = v_start.1;

        while point < limit {
            point += 1;
            let tag = tag_of(point as usize);
            match tag {
                1 => {
                    // emit a single line_to
                    let (x, y) = self.point(point as usize, flipped);
                    self.line_to(x, y)?;
                }
                0 => {
                    // consume conic arcs
                    let mut v_control = self.point(point as usize, flipped);
                    loop {
                        if point < limit {
                            point += 1;
                            let tag = tag_of(point as usize);
                            let (x, y) = self.point(point as usize, flipped);
                            if tag == 1 {
                                self.conic_to(v_control.0, v_control.1, x, y)?;
                                break;
                            }
                            if tag != 0 {
                                return Err(RasterError::InvalidOutline);
                            }
                            let v_middle = ((v_control.0 + x) / 2, (v_control.1 + y) / 2);
                            self.conic_to(v_control.0, v_control.1, v_middle.0, v_middle.1)?;
                            v_control = (x, y);
                        } else {
                            self.conic_to(v_control.0, v_control.1, v_start.0, v_start.1)?;
                            return Ok(());
                        }
                    }
                }
                _ => {
                    // FT_CURVE_TAG_CUBIC
                    if point + 1 > limit || tag_of(point as usize + 1) != 2 {
                        return Err(RasterError::InvalidOutline);
                    }
                    point += 2;
                    let (x1, y1) = self.point(point as usize - 2, flipped);
                    let (x2, y2) = self.point(point as usize - 1, flipped);
                    if point <= limit {
                        let (x3, y3) = self.point(point as usize, flipped);
                        self.cubic_to(x1, y1, x2, y2, x3, y3)?;
                        continue;
                    }
                    self.cubic_to(x1, y1, x2, y2, v_start.0, v_start.1)?;
                    return Ok(());
                }
            }
        }
        // close the contour with a line segment
        self.line_to(v_start.0, v_start.1)
    }

    /// `Convert_Glyph`: make the profiles list of the outline.
    fn convert_glyph(&mut self, flipped: bool) -> Result<(), RasterError> {
        self.f_profile = NIL;
        self.c_profile = NIL;
        self.top = 0;
        self.max_buff = POOL - 1; // top reserve
        self.num_turns = 0;
        self.num_profs = 0;

        let mut first;
        let mut last: isize = -1;
        for i in 0..self.outline.contours.len() {
            self.state = State::Unknown;
            self.g_profile = NIL;
            first = (last + 1) as usize;
            last = self.outline.contours[i] as isize;
            if last < first as isize || last as usize >= self.outline.points.len() {
                return Err(RasterError::InvalidOutline);
            }
            self.decompose_curve(first, last as usize, flipped)?;
            // the contour can have no profile if it was too small to be
            // drawn or degenerate
            if self.g_profile == NIL {
                continue;
            }
            // we must now check whether the extreme arcs join or not
            if self.frac(self.last_y) == 0
                && self.last_y >= self.min_y
                && self.last_y <= self.max_y
                && (self.profs[self.g_profile].flags & FLOW_UP) == (self.profs[self.c_profile].flags & FLOW_UP)
            {
                self.top -= 1;
            }
            self.end_profile()?;
            if self.f_profile == NIL {
                self.f_profile = self.g_profile;
            }
        }
        if self.f_profile != NIL {
            self.finalize_profile_table();
        }
        Ok(())
    }

    fn get(&self, s: Slot, heads: &[usize; 3]) -> usize {
        match s {
            Slot::Head(i) => heads[i],
            Slot::Link(p) => self.profs[p].link,
        }
    }

    fn put(&mut self, s: Slot, heads: &mut [usize; 3], v: usize) {
        match s {
            Slot::Head(i) => heads[i] = v,
            Slot::Link(p) => self.profs[p].link = v,
        }
    }

    /// `InsNew`: insert *profile* in list *list*, sorted by coordinate.
    fn ins_new(&mut self, heads: &mut [usize; 3], list: usize, profile: usize) {
        let mut old = Slot::Head(list);
        let mut current = heads[list];
        let x = self.profs[profile].x;
        while current != NIL && self.profs[current].x < x {
            old = Slot::Link(current);
            current = self.profs[current].link;
        }
        self.profs[profile].link = current;
        self.put(old, heads, profile);
    }

    /// `Increment`: advance the profiles of list *list* to the next scanline,
    /// remove the exhausted ones and keep the list sorted.
    fn increment(&mut self, heads: &mut [usize; 3], list: usize, flow: i32) {
        let mut old = Slot::Head(list);
        loop {
            let current = self.get(old, heads);
            if current == NIL {
                break;
            }
            let p = &mut self.profs[current];
            p.height -= 1;
            if p.height != 0 {
                p.offset += flow;
                p.x = self.pool[current + PROFILE_LONGS + p.offset as usize];
                old = Slot::Link(current);
            } else {
                let link = p.link;
                self.put(old, heads, link); // remove
            }
        }
        // then make sure the list remains sorted
        let mut old = Slot::Head(list);
        let mut current = heads[list];
        if current == NIL {
            return;
        }
        while self.profs[current].link != NIL {
            let next = self.profs[current].link;
            if self.profs[current].x <= self.profs[next].x {
                old = Slot::Link(current);
                current = next;
            } else {
                self.put(old, heads, next);
                self.profs[current].link = self.profs[next].link;
                self.profs[next].link = current;
                // this is likely the only necessary swap -- restart
                old = Slot::Head(list);
                current = heads[list];
            }
        }
        let _ = old;
    }

    fn sweep_init(&mut self, min: i32) {
        if !self.horizontal {
            self.b_line = self.b_origin - min as isize * self.b_pitch as isize;
        }
    }

    fn sweep_step(&mut self) {
        if !self.horizontal {
            self.b_line -= self.b_pitch as isize;
        }
    }

    fn sweep_span(&mut self, y: i32, x1: i64, x2: i64) {
        if self.horizontal {
            self.horizontal_sweep_span(y, x1, x2)
        } else {
            self.vertical_sweep_span(x1, x2)
        }
    }

    fn sweep_drop(&mut self, y: i32, x1: i64, x2: i64) {
        if self.horizontal {
            self.horizontal_sweep_drop(y, x1, x2)
        } else {
            self.vertical_sweep_drop(x1, x2)
        }
    }

    fn vertical_sweep_span(&mut self, x1: i64, x2: i64) {
        let mut e1 = self.trunc(self.ceiling(x1)) as i32;
        let mut e2 = self.trunc(self.floor(x2)) as i32;
        if e2 >= 0 && e1 <= self.b_right {
            if e1 < 0 {
                e1 = 0;
            }
            if e2 > self.b_right {
                e2 = self.b_right;
            }
            let c1 = e1 >> 3;
            let mut c2 = e2 >> 3;
            let f1 = (0xFFu32 >> (e1 & 7)) as u8;
            let f2 = (!0x7Fi32 >> (e2 & 7)) as u8;
            let mut target = (self.b_line + c1 as isize) as usize;
            c2 -= c1;
            if c2 > 0 {
                self.bits[target] |= f1;
                loop {
                    c2 -= 1;
                    if c2 <= 0 {
                        break;
                    }
                    target += 1;
                    self.bits[target] = 0xFF;
                }
                self.bits[target + 1] |= f2;
            } else {
                self.bits[target] |= f1 & f2;
            }
        }
    }

    fn vertical_sweep_drop(&mut self, x1: i64, x2: i64) {
        let mut e1 = self.trunc(x1) as i32;
        let e2 = self.trunc(x2) as i32;
        // undocumented but confirmed: if the drop-out would result in a
        // pixel outside of the bounding box, use the pixel inside of the
        // bounding box instead
        if e1 < 0 || e1 > self.b_right {
            e1 = e2;
        } else if e2 >= 0 && e2 <= self.b_right {
            // otherwise check that the other pixel isn't set
            let c1 = (self.b_line + (e2 >> 3) as isize) as usize;
            let f1 = 0x80u8 >> (e2 & 7);
            if self.bits[c1] & f1 != 0 {
                return;
            }
        }
        if e1 >= 0 && e1 <= self.b_right {
            let c1 = (self.b_line + (e1 >> 3) as isize) as usize;
            let f1 = 0x80u8 >> (e1 & 7);
            self.bits[c1] |= f1;
        }
    }

    /// The byte of column *y* (the horizontal sweep's scanline) in row *e*.
    #[inline(always)]
    fn hbyte(&self, y: i32, e: i64) -> usize {
        (self.b_origin + (y >> 3) as isize - e as isize * self.b_pitch as isize) as usize
    }

    fn horizontal_sweep_span(&mut self, y: i32, x1: i64, x2: i64) {
        let e1 = self.ceiling(x1);
        let e2 = self.floor(x2);
        // the vertical sweep mishandles horizontal lines through pixel
        // centers, so perfectly aligned span edges are checked here
        if x1 == e1 {
            let e1 = self.trunc(e1);
            if e1 >= 0 && e1 <= self.b_top as i64 {
                let b = self.hbyte(y, e1);
                self.bits[b] |= 0x80u8 >> (y & 7);
            }
        }
        if x2 == e2 {
            let e2 = self.trunc(e2);
            if e2 >= 0 && e2 <= self.b_top as i64 {
                let b = self.hbyte(y, e2);
                self.bits[b] |= 0x80u8 >> (y & 7);
            }
        }
    }

    fn horizontal_sweep_drop(&mut self, y: i32, x1: i64, x2: i64) {
        let mut e1 = self.trunc(x1) as i32;
        let e2 = self.trunc(x2) as i32;
        let f1 = 0x80u8 >> (y & 7);
        // undocumented but confirmed: if the drop-out would result in a
        // pixel outside of the bounding box, use the pixel inside of the
        // bounding box instead
        if e1 < 0 || e1 > self.b_top {
            e1 = e2;
        } else if e2 >= 0 && e2 <= self.b_top {
            // otherwise check that the other pixel isn't set
            if self.bits[self.hbyte(y, e2 as i64)] & f1 != 0 {
                return;
            }
        }
        if e1 >= 0 && e1 <= self.b_top {
            let b = self.hbyte(y, e1 as i64);
            self.bits[b] |= f1;
        }
    }

    /// `Draw_Sweep`: sweep the scanlines of the profiles.
    fn draw_sweep(&mut self) {
        const WAITING: usize = 0;
        const LEFT: usize = 1;
        const RIGHT: usize = 2;
        let mut heads = [self.f_profile, NIL, NIL];

        // use y_turns to set the drawing range
        let min_y = self.pool[self.max_buff] as i32;
        let max_y = self.pool[self.max_buff + self.num_turns as usize] as i32 - 1;

        self.sweep_init(min_y);

        let mut y = min_y;
        while y <= max_y {
            // check waiting list for new profile activations
            let mut q = Slot::Head(WAITING);
            loop {
                let p = self.get(q, &heads);
                if p == NIL {
                    break;
                }
                if self.profs[p].start == y {
                    let link = self.profs[p].link;
                    self.put(q, &mut heads, link); // remove
                    // each active list contains profiles with the same flow
                    if self.profs[p].flags & FLOW_UP != 0 {
                        self.ins_new(&mut heads, LEFT, p);
                    } else {
                        self.ins_new(&mut heads, RIGHT, p);
                    }
                } else {
                    q = Slot::Link(p);
                }
            }

            self.max_buff += 1;
            let y_turn = self.pool[self.max_buff] as i32;

            loop {
                // let's trace
                let mut dropouts = 0;
                let mut p_left = heads[LEFT];
                let mut p_right = heads[RIGHT];
                while p_left != NIL && p_right != NIL {
                    let mut x1 = self.profs[p_left].x;
                    let mut x2 = self.profs[p_right].x;
                    // TrueType should have x2 > x1, but can be opposite by
                    // mistake or in CFF/Type1, fix it then
                    if x1 > x2 {
                        std::mem::swap(&mut x1, &mut x2);
                    }
                    if self.ceiling(x1) <= self.floor(x2) {
                        self.sweep_span(y, x1, x2);
                    } else {
                        // otherwise, bottom ceiling > top floor: a drop-out
                        let control = self.profs[p_left].flags & 7;
                        let skip = control & 2 != 0
                            || (control & 1 != 0
                                && ((self.profs[p_left].height == 1
                                    && self.profs[p_left].next == p_right
                                    && !(self.profs[p_left].flags & OVERSHOOT_TOP != 0
                                        && x2 - x1 >= self.precision_half))
                                    || (self.profs[p_left].offset == 0
                                        && self.profs[p_right].next == p_left
                                        && !(self.profs[p_left].flags & OVERSHOOT_BOTTOM != 0
                                            && x2 - x1 >= self.precision_half))));
                        if !skip {
                            // select the pixel to set and the other pixel
                            if control & 4 != 0 {
                                x2 = self.smart(x1, x2);
                                x1 = if x1 > x2 { x2 + self.precision } else { x2 - self.precision };
                            } else {
                                x2 = self.floor(x2);
                                x1 = self.ceiling(x1);
                            }
                            self.profs[p_left].x = x2;
                            self.profs[p_right].x = x1;
                            // mark profile for drop-out processing
                            self.profs[p_left].flags |= DROPOUT;
                            dropouts += 1;
                        }
                    }
                    p_left = self.profs[p_left].link;
                    p_right = self.profs[p_right].link;
                }

                // handle drop-outs _after_ the span drawing
                let mut p_left = heads[LEFT];
                let mut p_right = heads[RIGHT];
                while dropouts > 0 {
                    if self.profs[p_left].flags & DROPOUT != 0 {
                        self.sweep_drop(y, self.profs[p_left].x, self.profs[p_right].x);
                        self.profs[p_left].flags &= !DROPOUT;
                        dropouts -= 1;
                    }
                    p_left = self.profs[p_left].link;
                    p_right = self.profs[p_right].link;
                }

                self.sweep_step();
                self.increment(&mut heads, LEFT, 1);
                self.increment(&mut heads, RIGHT, -1);

                y += 1;
                if y >= y_turn {
                    break;
                }
            }
        }
    }

    /// `Render_Single_Pass`: one sweep with sub-banding.
    fn render_single_pass(&mut self, flipped: bool, mut y_min: i32, mut y_max: i32) -> Result<(), RasterError> {
        let mut band_stack = [0i32; 32];
        let mut band_top: i32 = 0;
        loop {
            self.min_y = y_min as i64 * self.precision;
            self.max_y = y_max as i64 * self.precision;
            match self.convert_glyph(flipped) {
                Err(RasterError::Overflow) => {
                    // sub-banding
                    if y_min == y_max || band_top as usize >= band_stack.len() {
                        return Err(RasterError::Overflow);
                    }
                    let y_mid = (y_min + y_max) >> 1;
                    band_stack[band_top as usize] = y_min;
                    band_top += 1;
                    y_min = y_mid + 1;
                }
                Err(e) => return Err(e),
                Ok(()) => {
                    if self.f_profile != NIL {
                        self.draw_sweep();
                    }
                    band_top -= 1;
                    if band_top < 0 {
                        break;
                    }
                    y_max = y_min - 1;
                    y_min = band_stack[band_top as usize];
                }
            }
        }
        Ok(())
    }

    /// `Render_Glyph`.
    fn render_glyph(&mut self) -> Result<(), RasterError> {
        self.set_high_precision(self.flags & OUTLINE_HIGH_PRECISION != 0);
        self.drop_out_control = 0;
        if self.flags & OUTLINE_IGNORE_DROPOUTS != 0 {
            self.drop_out_control |= 2;
        }
        if self.flags & OUTLINE_SMART_DROPOUTS != 0 {
            self.drop_out_control |= 4;
        }
        if self.flags & OUTLINE_INCLUDE_STUBS == 0 {
            self.drop_out_control |= 1;
        }
        // vertical sweep
        self.horizontal = false;
        self.render_single_pass(false, 0, self.b_top)?;
        // horizontal sweep
        if self.flags & OUTLINE_SINGLE_PASS == 0 {
            self.horizontal = true;
            self.render_single_pass(true, 0, self.b_right)?;
        }
        Ok(())
    }
}

/// `Split_Conic`: subdivide the conic Bezier at `base[at..]` into two.
fn split_conic(base: &mut [(i64, i64)], at: usize) {
    let b = &mut base[at..at + 5];
    b[4].0 = b[2].0;
    let a = b[0].0 + b[1].0;
    let c = b[1].0 + b[2].0;
    b[3].0 = c >> 1;
    b[2].0 = (a + c) >> 2;
    b[1].0 = a >> 1;

    b[4].1 = b[2].1;
    let a = b[0].1 + b[1].1;
    let c = b[1].1 + b[2].1;
    b[3].1 = c >> 1;
    b[2].1 = (a + c) >> 2;
    b[1].1 = a >> 1;
}

/// `Split_Cubic`: subdivide the cubic Bezier at `base[at..]` into two.
fn split_cubic(base: &mut [(i64, i64)], at: usize) {
    let b = &mut base[at..at + 7];
    b[6].0 = b[3].0;
    let mut a = b[0].0 + b[1].0;
    let bb = b[1].0 + b[2].0;
    let mut c = b[2].0 + b[3].0;
    b[5].0 = c >> 1;
    c += bb;
    b[4].0 = c >> 2;
    b[1].0 = a >> 1;
    a += bb;
    b[2].0 = a >> 2;
    b[3].0 = (a + c) >> 3;

    b[6].1 = b[3].1;
    let mut a = b[0].1 + b[1].1;
    let bb = b[1].1 + b[2].1;
    let mut c = b[2].1 + b[3].1;
    b[5].1 = c >> 1;
    c += bb;
    b[4].1 = c >> 2;
    b[1].1 = a >> 1;
    a += bb;
    b[2].1 = a >> 2;
    b[3].1 = (a + c) >> 3;
}

/// The bitmap box (`x_left`, `y_top`, width, height) that
/// `ft_glyphslot_preset_bitmap` gives `FT_RENDER_MODE_MONO` for an outline
/// of control box *cbox*: rounded so that the center of a pixel is always
/// included.
pub fn mono_pixel_box(cbox: BBox) -> (i64, i64, i64, i64) {
    // rough estimate of pixel box
    let mut pbox = BBox { x_min: cbox.x_min >> 6, y_min: cbox.y_min >> 6, x_max: cbox.x_max >> 6, y_max: cbox.y_max >> 6 };
    // tiny remainder box
    let rem = BBox { x_min: cbox.x_min & 63, y_min: cbox.y_min & 63, x_max: cbox.x_max & 63, y_max: cbox.y_max & 63 };
    pbox.x_min += (rem.x_min + 31) >> 6;
    pbox.x_max += (rem.x_max + 32) >> 6;
    // if the bbox collapsed, add a pixel based on the total rounding
    // remainder to cover most of the original cbox
    if pbox.x_min == pbox.x_max {
        if ((rem.x_min + 31) & 63) - 31 + ((rem.x_max + 32) & 63) - 32 < 0 {
            pbox.x_min -= 1;
        } else {
            pbox.x_max += 1;
        }
    }
    pbox.y_min += (rem.y_min + 31) >> 6;
    pbox.y_max += (rem.y_max + 32) >> 6;
    if pbox.y_min == pbox.y_max {
        if ((rem.y_min + 31) & 63) - 31 + ((rem.y_max + 32) & 63) - 32 < 0 {
            pbox.y_min -= 1;
        } else {
            pbox.y_max += 1;
        }
    }
    (pbox.x_min, pbox.y_max, pbox.x_max - pbox.x_min, pbox.y_max - pbox.y_min)
}

/// `ft_black_render`: render *outline* (already placed in the bitmap: its
/// pixel (0, 0) is the bottom-left one) into the 1-bit bitmap *bits* of
/// *width* x *rows* pixels and *pitch* bytes per row, the top row first.
/// *flags* are the outline's `FT_OUTLINE_*` flags.
pub fn render(outline: &Outline, flags: u32, bits: &mut [u8], width: u32, rows: u32, pitch: usize) -> Result<(), RasterError> {
    // return immediately if the outline is empty
    if outline.points.is_empty() || outline.contours.is_empty() {
        return Ok(());
    }
    if outline.points.len() != *outline.contours.last().unwrap() as usize + 1 {
        return Err(RasterError::InvalidOutline);
    }
    // nothing to do
    if width == 0 || rows == 0 {
        return Ok(());
    }
    let b_top = rows as i32 - 1;
    // (the pool keeps its allocation between renders; it is written before
    // it is read, as FreeType's uninitialized stack buffer is)
    let mut pools = POOLS.take();
    pools.0.resize(POOL, 0);
    pools.1.resize(POOL, BLANK);
    let mut w = Worker {
        precision_bits: 0,
        precision: 0,
        precision_half: 0,
        precision_scale: 0,
        precision_step: 0,
        pool: &mut pools.0,
        profs: &mut pools.1,
        max_buff: 0,
        top: 0,
        drop_out_control: 0,
        last_x: 0,
        last_y: 0,
        min_y: 0,
        max_y: 0,
        num_profs: 0,
        num_turns: 0,
        c_profile: NIL,
        f_profile: NIL,
        g_profile: NIL,
        state: State::Unknown,
        outline,
        flags,
        b_top,
        b_right: width as i32 - 1,
        b_pitch: pitch as i32,
        bits,
        b_origin: b_top as isize * pitch as isize,
        b_line: 0,
        horizontal: false,
    };
    let res = w.render_glyph();
    POOLS.set(pools);
    res
}

thread_local! {
    static POOLS: std::cell::Cell<(Vec<i64>, Vec<Profile>)> = const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_record_size() {
        // LP64: 40 bytes before `x`; LLP64 (Windows): 36
        if cfg!(windows) {
            assert_eq!((LONG_BYTES, PROFILE_LONGS, POOL), (4, 9, 4096));
        } else if usize::BITS == 64 {
            assert_eq!((LONG_BYTES, PROFILE_LONGS, POOL), (8, 5, 2048));
        }
    }

    #[test]
    fn square() {
        // a 4x4 pixel square at (1, 1) in a 6x6 bitmap
        let o = Outline {
            points: vec![(64, 64), (64, 320), (320, 320), (320, 64)],
            tags: vec![1; 4],
            contours: vec![3],
            ..Default::default()
        };
        let mut bits = vec![0u8; 6 * 2];
        render(&o, OUTLINE_HIGH_PRECISION, &mut bits, 6, 6, 2).unwrap();
        let rows: Vec<u8> = bits.chunks(2).map(|r| r[0]).collect();
        assert_eq!(rows, vec![0, 0b0111_1000, 0b0111_1000, 0b0111_1000, 0b0111_1000, 0]);
    }

    #[test]
    fn rings_need_bands() {
        // 16 nested squares in a 512x512 bitmap, as TrueType orients them
        // (filled rings clockwise, holes counterclockwise): far more profile
        // rows than the render pool holds, so both passes bisect bands.
        let (n, step) = (512i64, 16i64);
        let mut o = Outline::default();
        for k in 0..16 {
            let (a, b) = (64 * step * k, 64 * (n - step * k));
            let mut sq = vec![(a, a), (a, b), (b, b), (b, a)];
            if k % 2 == 1 {
                sq.reverse();
            }
            o.points.extend(sq);
            o.tags.extend([1; 4]);
            o.contours.push(o.points.len() as u16 - 1);
        }
        let pitch = (n / 8) as usize;
        let mut bits = vec![0u8; pitch * n as usize];
        render(&o, OUTLINE_HIGH_PRECISION, &mut bits, n as u32, n as u32, pitch).unwrap();
        for y in 0..n {
            for x in 0..n {
                let inside = (x.min(n - 1 - x).min(y).min(n - 1 - y) / step).min(15) + 1;
                let set = bits[y as usize * pitch + (x / 8) as usize] & (0x80 >> (x % 8)) != 0;
                assert_eq!(set, inside % 2 == 1, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn mono_box() {
        // a collapsed box gains a pixel
        assert_eq!(mono_pixel_box(BBox { x_min: 10, y_min: 10, x_max: 20, y_max: 20 }), (0, 1, 1, 1));
        assert_eq!(mono_pixel_box(BBox { x_min: 0, y_min: 0, x_max: 0, y_max: 0 }), (0, 1, 1, 1));
        assert_eq!(mono_pixel_box(BBox { x_min: 33, y_min: -100, x_max: 200, y_max: 95 }), (1, 1, 2, 3));
    }
}
