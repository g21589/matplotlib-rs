//! Port of `agg::rasterizer_cells_aa`, `agg::rasterizer_sl_clip<ras_conv_dbl>`
//! and `agg::rasterizer_scanline_aa`.

use super::basics::*;
use super::scanline::Scanline;
use super::trans_affine::TransAffine;

#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub x: i32,
    pub y: i32,
    pub cover: i32,
    pub area: i32,
}

impl Cell {
    const INITIAL: Cell = Cell { x: 0x7FFFFFFF, y: 0x7FFFFFFF, cover: 0, area: 0 };
}

/// The first `PENDING` integer segments of a path are buffered before their
/// cells are generated.  If all of them are horizontal or vertical
/// (rectangles, their strokes and other rectilinear outlines), the scanlines
/// are swept row by row from the vertical segments (`Rectilinear`): each row
/// gets the same cells as `line` would generate (horizontal segments generate
/// none), without storing and sorting a cell for every row of every edge.
/// Otherwise the buffered segments are replayed through `line` in order.
const PENDING: usize = 16;

/// Vertical segments (x, y_low, y_high, sign) of a rectilinear outline.
#[derive(Clone, Copy)]
struct Rectilinear {
    segs: [(i32, i32, i32, i32); PENDING],
    n: usize,
    /// The rows that can have cells.
    row_lo: i32,
    row_hi: i32,
    /// Whether the contributions cancel exactly in every cell.
    empty: bool,
    /// Whether `line` would store any cell (it stores cells whose
    /// contributions cancel only later, and renderers act on whether the
    /// rasterizer has cells at all).
    has_cells: bool,
}

/// The current-cell bookkeeping of `CellsAa::line_cells` for horizontal and
/// vertical segments, without storing cells: `line` returns whether a cell
/// would be stored.
struct CellProbe {
    x: i32,
    y: i32,
    cover: i32,
    area: i32,
}

impl CellProbe {
    #[inline]
    fn set(&mut self, x: i32, y: i32) -> bool {
        if self.x != x || self.y != y {
            if (self.area | self.cover) != 0 {
                return true;
            }
            self.x = x;
            self.y = y;
            self.cover = 0;
            self.area = 0;
        }
        false
    }

    fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32) -> bool {
        const DX_LIMIT: i32 = 16384 << POLY_SUBPIXEL_SHIFT;
        let dx = x2.wrapping_sub(x1);
        if dx >= DX_LIMIT || dx <= -DX_LIMIT {
            let cx = (x1 >> 1) + (x2 >> 1) + ((x1 & 1) & (x2 & 1));
            let cy = (y1 >> 1) + (y2 >> 1) + ((y1 & 1) & (y2 & 1));
            return self.line(x1, y1, cx, cy) || self.line(cx, cy, x2, y2);
        }
        let (ex1, ex2) = (x1 >> POLY_SUBPIXEL_SHIFT, x2 >> POLY_SUBPIXEL_SHIFT);
        let (mut ey1, ey2) = (y1 >> POLY_SUBPIXEL_SHIFT, y2 >> POLY_SUBPIXEL_SHIFT);
        let (fy1, fy2) = (y1 & POLY_SUBPIXEL_MASK, y2 & POLY_SUBPIXEL_MASK);
        if self.set(ex1, ey1) {
            return true;
        }
        let two_fx = (x1 - (ex1 << POLY_SUBPIXEL_SHIFT)) << 1;
        if ey1 == ey2 {
            // render_hline: a horizontal line, or a vertical one within a row
            if fy1 == fy2 {
                return self.set(ex2, ey1);
            }
            let delta = fy2 - fy1;
            self.cover = self.cover.wrapping_add(delta);
            self.area = self.area.wrapping_add(two_fx.wrapping_mul(delta));
            return false;
        }
        // vertical line over several rows
        let (first, incr) = if y2 < y1 { (0, -1) } else { (POLY_SUBPIXEL_SCALE, 1) };
        let delta = first - fy1;
        self.cover = self.cover.wrapping_add(delta);
        self.area = self.area.wrapping_add(two_fx.wrapping_mul(delta));
        ey1 += incr;
        if self.set(ex1, ey1) {
            return true;
        }
        if ey1 != ey2 {
            // a full row (cover +-256) is stored when the next one starts
            return true;
        }
        let delta = fy2 - POLY_SUBPIXEL_SCALE + first;
        self.cover = self.cover.wrapping_add(delta);
        self.area = self.area.wrapping_add(two_fx.wrapping_mul(delta));
        false
    }
}

pub struct CellsAa {
    cells: Vec<Cell>,
    sorted_cells: Vec<Cell>,
    /// For each scanline (y - min_y): (start, num) into `sorted_cells`.
    sorted_y: Vec<(u32, u32)>,
    curr: Cell,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
    sorted: bool,
    pending: [(i32, i32, i32, i32); PENDING],
    npending: usize,
    deferring: bool,
    rect: Option<Rectilinear>,
    /// Scratch space of `sort_cells` for rows with many cells.
    acc: RowAccumulator,
}

/// Rows with at least this many cells are merged by `RowAccumulator`
/// instead of being sorted by comparison.
const MERGE_MIN_CELLS: usize = 32;

/// Sums the cells of one scanline by x in a dense table, as the sweep would
/// sum them, and writes back one cell per x that had cells, in order of x.
///
/// `sweep_cells` adds up consecutive cells of equal x before acting on them,
/// and the order in which they are added does not matter (wrapping integer
/// additions), so a row of such merged cells gives the same spans and covers
/// as the row sorted by x: every x that had a cell keeps one (also when its
/// contributions cancel), with the same sums.  The table is indexed by
/// x - (the row's smallest x), so it is used only when the row's cells are
/// dense enough in x; then this is linear in the number of cells where
/// sorting is not.
#[derive(Default)]
struct RowAccumulator {
    /// (stamp, cover, area) for each x of the row: the entry belongs to the
    /// current row only if its stamp is `stamp`, so the table is never
    /// cleared between rows.
    table: Vec<(u32, i32, i32)>,
    stamp: u32,
}

impl RowAccumulator {
    /// Merge *row* in place; returns the number of cells it now has, or
    /// None (row unchanged) if its x range is too wide for the table.
    fn merge_row(&mut self, row: &mut [Cell]) -> Option<usize> {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for c in row.iter() {
            lo = lo.min(c.x);
            hi = hi.max(c.x);
        }
        let range = (hi as i64 - lo as i64 + 1) as usize;
        if range > row.len().saturating_mul(4) {
            return None;
        }
        if self.table.len() < range {
            self.table.resize(range, (0, 0, 0));
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            // (stamps wrapped around: forget the old ones)
            self.table.iter_mut().for_each(|e| e.0 = 0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        let table = &mut self.table[..range];
        for c in row.iter() {
            let e = &mut table[(c.x - lo) as usize];
            if e.0 == stamp {
                e.1 = e.1.wrapping_add(c.cover);
                e.2 = e.2.wrapping_add(c.area);
            } else {
                *e = (stamp, c.cover, c.area);
            }
        }
        let y = row[0].y;
        let mut m = 0;
        for (i, e) in table.iter().enumerate() {
            if e.0 == stamp {
                row[m] = Cell { x: lo + i as i32, y, cover: e.1, area: e.2 };
                m += 1;
            }
        }
        Some(m)
    }
}

impl Default for CellsAa {
    fn default() -> Self {
        Self::new()
    }
}

impl CellsAa {
    pub fn new() -> Self {
        CellsAa {
            cells: Vec::new(),
            sorted_cells: Vec::new(),
            sorted_y: Vec::new(),
            curr: Cell::INITIAL,
            min_x: 0x7FFFFFFF,
            min_y: 0x7FFFFFFF,
            max_x: -0x7FFFFFFF,
            max_y: -0x7FFFFFFF,
            sorted: false,
            pending: [(0, 0, 0, 0); PENDING],
            npending: 0,
            deferring: true,
            rect: None,
            acc: RowAccumulator::default(),
        }
    }

    pub fn reset(&mut self) {
        self.cells.clear();
        self.curr = Cell::INITIAL;
        self.sorted = false;
        self.npending = 0;
        self.deferring = true;
        self.rect = None;
        self.min_x = 0x7FFFFFFF;
        self.min_y = 0x7FFFFFFF;
        self.max_x = -0x7FFFFFFF;
        self.max_y = -0x7FFFFFFF;
    }

    #[inline(always)]
    pub fn min_x(&self) -> i32 {
        self.min_x
    }
    #[inline(always)]
    pub fn min_y(&self) -> i32 {
        self.min_y
    }
    #[inline(always)]
    pub fn max_x(&self) -> i32 {
        self.max_x
    }
    #[inline(always)]
    pub fn max_y(&self) -> i32 {
        self.max_y
    }
    #[inline(always)]
    pub fn sorted(&self) -> bool {
        self.sorted
    }
    #[inline(always)]
    pub fn total_cells(&self) -> usize {
        match &self.rect {
            Some(r) => r.has_cells as usize,
            None => self.sorted_cells.len(),
        }
    }

    #[inline(always)]
    fn add_curr_cell(&mut self) {
        if (self.curr.area | self.curr.cover) != 0 {
            self.cells.push(self.curr);
        }
    }

    #[inline(always)]
    fn set_curr_cell(&mut self, x: i32, y: i32) {
        if self.curr.x != x || self.curr.y != y {
            self.add_curr_cell();
            self.curr.x = x;
            self.curr.y = y;
            self.curr.cover = 0;
            self.curr.area = 0;
        }
    }

    #[inline]
    fn render_hline(&mut self, ey: i32, x1: i32, y1: i32, x2: i32, y2: i32) {
        let mut ex1 = x1 >> POLY_SUBPIXEL_SHIFT;
        let ex2 = x2 >> POLY_SUBPIXEL_SHIFT;
        let fx1 = x1 & POLY_SUBPIXEL_MASK;
        let fx2 = x2 & POLY_SUBPIXEL_MASK;
        let mut y1 = y1;

        if y1 == y2 {
            self.set_curr_cell(ex2, ey);
            return;
        }

        if ex1 == ex2 {
            let delta = y2 - y1;
            self.curr.cover = self.curr.cover.wrapping_add(delta);
            self.curr.area = self.curr.area.wrapping_add((fx1 + fx2).wrapping_mul(delta));
            return;
        }

        let mut p = (POLY_SUBPIXEL_SCALE - fx1) * (y2 - y1);
        let mut first = POLY_SUBPIXEL_SCALE;
        let mut incr = 1;
        let mut dx = x2 - x1;

        if dx < 0 {
            p = fx1 * (y2 - y1);
            first = 0;
            incr = -1;
            dx = -dx;
        }

        let mut delta = p / dx;
        let mut modv = p % dx;
        if modv < 0 {
            delta -= 1;
            modv += dx;
        }

        self.curr.cover = self.curr.cover.wrapping_add(delta);
        self.curr.area = self.curr.area.wrapping_add((fx1 + first).wrapping_mul(delta));

        ex1 += incr;
        self.set_curr_cell(ex1, ey);
        y1 += delta;

        if ex1 != ex2 {
            p = POLY_SUBPIXEL_SCALE * (y2 - y1 + delta);
            let mut lift = p / dx;
            let mut rem = p % dx;
            if rem < 0 {
                lift -= 1;
                rem += dx;
            }
            modv -= dx;

            while ex1 != ex2 {
                delta = lift;
                modv += rem;
                if modv >= 0 {
                    modv -= dx;
                    delta += 1;
                }
                self.curr.cover = self.curr.cover.wrapping_add(delta);
                self.curr.area = self.curr.area.wrapping_add(POLY_SUBPIXEL_SCALE.wrapping_mul(delta));
                y1 += delta;
                ex1 += incr;
                self.set_curr_cell(ex1, ey);
            }
        }
        delta = y2 - y1;
        self.curr.cover = self.curr.cover.wrapping_add(delta);
        self.curr.area = self
            .curr
            .area
            .wrapping_add((fx2 + POLY_SUBPIXEL_SCALE - first).wrapping_mul(delta));
    }

    #[inline]
    pub fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32) {
        if self.deferring {
            if self.npending < PENDING {
                // (the bounds `line_cells` gives: those of the end points,
                // also when it splits a long line)
                for (x, y) in [(x1, y1), (x2, y2)] {
                    let (ex, ey) = (x >> POLY_SUBPIXEL_SHIFT, y >> POLY_SUBPIXEL_SHIFT);
                    self.min_x = self.min_x.min(ex);
                    self.max_x = self.max_x.max(ex);
                    self.min_y = self.min_y.min(ey);
                    self.max_y = self.max_y.max(ey);
                }
                self.pending[self.npending] = (x1, y1, x2, y2);
                self.npending += 1;
                return;
            }
            self.flush_pending();
        }
        // A segment within the current cell, as most are when a path has
        // several vertices per pixel: what `line_cells` does for it.  (The
        // cell is within the bounds, as the segment that entered it was.)
        let (ex, ey) = (self.curr.x, self.curr.y);
        if (x1 >> POLY_SUBPIXEL_SHIFT) == ex
            && (x2 >> POLY_SUBPIXEL_SHIFT) == ex
            && (y1 >> POLY_SUBPIXEL_SHIFT) == ey
            && (y2 >> POLY_SUBPIXEL_SHIFT) == ey
        {
            let delta = y2 - y1;
            let fx = (x1 & POLY_SUBPIXEL_MASK) + (x2 & POLY_SUBPIXEL_MASK);
            self.curr.cover = self.curr.cover.wrapping_add(delta);
            self.curr.area = self.curr.area.wrapping_add(fx.wrapping_mul(delta));
            return;
        }
        self.line_cells(x1, y1, x2, y2);
    }

    /// Generate the cells of the buffered segments, and of all later ones
    /// directly.
    fn flush_pending(&mut self) {
        self.deferring = false;
        let n = std::mem::take(&mut self.npending);
        for i in 0..n {
            let (x1, y1, x2, y2) = self.pending[i];
            self.line_cells(x1, y1, x2, y2);
        }
    }

    /// Whether the buffered segments are all horizontal or vertical; if so
    /// record their vertical segments for `Rectilinear` sweeping.
    fn try_rectilinear(&mut self) -> bool {
        let mut r = Rectilinear {
            segs: [(0, 0, 0, 0); PENDING],
            n: 0,
            row_lo: i32::MAX,
            row_hi: i32::MIN,
            empty: true,
            has_cells: true,
        };
        for &(x1, y1, x2, y2) in &self.pending[..self.npending] {
            if y1 == y2 {
                continue; // horizontal (or empty): only moves the current cell
            }
            if x1 != x2 {
                return false;
            }
            let seg = if y1 < y2 { (x1, y1, y2, 1) } else { (x1, y2, y1, -1) };
            r.segs[r.n] = seg;
            r.n += 1;
            r.row_lo = r.row_lo.min(seg.1 >> POLY_SUBPIXEL_SHIFT);
            r.row_hi = r.row_hi.max(seg.2 >> POLY_SUBPIXEL_SHIFT);
        }
        // Identical segments of opposite directions (e.g. both sides of a
        // rectangle narrower than a subpixel) cancel in every cell.
        let segs = &mut r.segs[..r.n];
        segs.sort_unstable();
        let mut i = 0;
        while i < segs.len() {
            let mut j = i;
            let mut sum = 0;
            while j < segs.len() && segs[j].0 == segs[i].0 && segs[j].1 == segs[i].1 && segs[j].2 == segs[i].2 {
                sum += segs[j].3;
                j += 1;
            }
            if sum != 0 {
                r.empty = false;
                break;
            }
            i = j;
        }
        // (stops at the first stored cell: usually within the first rows)
        let mut probe = CellProbe { x: Cell::INITIAL.x, y: Cell::INITIAL.y, cover: 0, area: 0 };
        r.has_cells = self.pending[..self.npending].iter().any(|&(x1, y1, x2, y2)| probe.line(x1, y1, x2, y2))
            || (probe.area | probe.cover) != 0;
        self.rect = Some(r);
        true
    }

    /// The cells `line` gives row *y* of the `Rectilinear` outline, in
    /// *out* sorted by x; returns their number.
    #[inline]
    fn rectilinear_row(r: &Rectilinear, y: i32, out: &mut [Cell; PENDING]) -> usize {
        let bottom = y << POLY_SUBPIXEL_SHIFT;
        let top = bottom + POLY_SUBPIXEL_SCALE;
        let mut n = 0;
        for &(x, lo, hi, sign) in &r.segs[..r.n] {
            let overlap = hi.min(top) - lo.max(bottom);
            if overlap <= 0 {
                continue;
            }
            let ex = x >> POLY_SUBPIXEL_SHIFT;
            let two_fx = (x - (ex << POLY_SUBPIXEL_SHIFT)) << 1;
            let cover = sign * overlap;
            let cell = Cell { x: ex, y, cover, area: two_fx.wrapping_mul(cover) };
            // insertion by x (cells of equal x are summed by the sweep)
            let mut k = n;
            while k > 0 && out[k - 1].x > cell.x {
                out[k] = out[k - 1];
                k -= 1;
            }
            out[k] = cell;
            n += 1;
        }
        n
    }

    fn line_cells(&mut self, x1: i32, y1: i32, x2: i32, y2: i32) {
        const DX_LIMIT: i32 = 16384 << POLY_SUBPIXEL_SHIFT;
        let dx = x2.wrapping_sub(x1);
        if dx >= DX_LIMIT || dx <= -DX_LIMIT {
            let cx = (x1 >> 1) + (x2 >> 1) + ((x1 & 1) & (x2 & 1));
            let cy = (y1 >> 1) + (y2 >> 1) + ((y1 & 1) & (y2 & 1));
            self.line_cells(x1, y1, cx, cy);
            self.line_cells(cx, cy, x2, y2);
            return;
        }

        let mut dy = y2.wrapping_sub(y1);
        let ex1 = x1 >> POLY_SUBPIXEL_SHIFT;
        let ex2 = x2 >> POLY_SUBPIXEL_SHIFT;
        let mut ey1 = y1 >> POLY_SUBPIXEL_SHIFT;
        let ey2 = y2 >> POLY_SUBPIXEL_SHIFT;
        let fy1 = y1 & POLY_SUBPIXEL_MASK;
        let fy2 = y2 & POLY_SUBPIXEL_MASK;

        if ex1 < self.min_x {
            self.min_x = ex1;
        }
        if ex1 > self.max_x {
            self.max_x = ex1;
        }
        if ey1 < self.min_y {
            self.min_y = ey1;
        }
        if ey1 > self.max_y {
            self.max_y = ey1;
        }
        if ex2 < self.min_x {
            self.min_x = ex2;
        }
        if ex2 > self.max_x {
            self.max_x = ex2;
        }
        if ey2 < self.min_y {
            self.min_y = ey2;
        }
        if ey2 > self.max_y {
            self.max_y = ey2;
        }

        self.set_curr_cell(ex1, ey1);

        // everything is on a single hline
        if ey1 == ey2 {
            self.render_hline(ey1, x1, fy1, x2, fy2);
            return;
        }

        let mut incr = 1;
        if dx == 0 {
            let ex = x1 >> POLY_SUBPIXEL_SHIFT;
            let two_fx = (x1 - (ex << POLY_SUBPIXEL_SHIFT)) << 1;
            let mut first = POLY_SUBPIXEL_SCALE;
            if dy < 0 {
                first = 0;
                incr = -1;
            }
            let mut delta = first - fy1;
            self.curr.cover = self.curr.cover.wrapping_add(delta);
            self.curr.area = self.curr.area.wrapping_add(two_fx.wrapping_mul(delta));

            ey1 += incr;
            self.set_curr_cell(ex, ey1);

            delta = first + first - POLY_SUBPIXEL_SCALE;
            let area = two_fx.wrapping_mul(delta);
            while ey1 != ey2 {
                self.curr.cover = delta;
                self.curr.area = area;
                ey1 += incr;
                self.set_curr_cell(ex, ey1);
            }
            delta = fy2 - POLY_SUBPIXEL_SCALE + first;
            self.curr.cover = self.curr.cover.wrapping_add(delta);
            self.curr.area = self.curr.area.wrapping_add(two_fx.wrapping_mul(delta));
            return;
        }

        // ok, we have to render several hlines
        let mut p = (POLY_SUBPIXEL_SCALE - fy1).wrapping_mul(dx);
        let mut first = POLY_SUBPIXEL_SCALE;

        if dy < 0 {
            p = fy1.wrapping_mul(dx);
            first = 0;
            incr = -1;
            dy = -dy;
        }

        let mut delta = p / dy;
        let mut modv = p % dy;

        if modv < 0 {
            delta -= 1;
            modv += dy;
        }

        let mut x_from = x1 + delta;
        self.render_hline(ey1, x1, fy1, x_from, first);

        ey1 += incr;
        self.set_curr_cell(x_from >> POLY_SUBPIXEL_SHIFT, ey1);

        if ey1 != ey2 {
            p = POLY_SUBPIXEL_SCALE.wrapping_mul(dx);
            let mut lift = p / dy;
            let mut rem = p % dy;

            if rem < 0 {
                lift -= 1;
                rem += dy;
            }
            modv -= dy;

            while ey1 != ey2 {
                delta = lift;
                modv += rem;
                if modv >= 0 {
                    modv -= dy;
                    delta += 1;
                }

                let x_to = x_from + delta;
                self.render_hline(ey1, x_from, POLY_SUBPIXEL_SCALE - first, x_to, first);
                x_from = x_to;

                ey1 += incr;
                self.set_curr_cell(x_from >> POLY_SUBPIXEL_SHIFT, ey1);
            }
        }
        self.render_hline(ey1, x_from, POLY_SUBPIXEL_SCALE - first, x2, fy2);
    }

    /// Sort the cells (or, if *rectilinear* and the path is rectilinear,
    /// prepare its row by row sweep).
    pub fn sort_cells(&mut self, rectilinear: bool) {
        if self.sorted {
            return; // Perform sort only the first time.
        }
        if self.deferring {
            if rectilinear && self.try_rectilinear() {
                self.sorted = true;
                return;
            }
            self.flush_pending();
        }

        self.add_curr_cell();
        self.curr.x = 0x7FFFFFFF;
        self.curr.y = 0x7FFFFFFF;
        self.curr.cover = 0;
        self.curr.area = 0;

        self.sorted_cells.clear();
        self.sorted_y.clear();
        if self.cells.is_empty() {
            return;
        }

        // Counting sort by y, then sort each row by x.  The relative order of
        // cells sharing the same x is irrelevant because the sweep sums them.
        let rows = (self.max_y - self.min_y + 1) as usize;
        self.sorted_y.resize(rows, (0, 0));
        for c in &self.cells {
            self.sorted_y[(c.y - self.min_y) as usize].0 += 1;
        }
        let mut start = 0u32;
        for sy in self.sorted_y.iter_mut() {
            let v = sy.0;
            sy.0 = start;
            start += v;
        }
        self.sorted_cells.resize(self.cells.len(), Cell::INITIAL);
        for c in &self.cells {
            let sy = &mut self.sorted_y[(c.y - self.min_y) as usize];
            self.sorted_cells[(sy.0 + sy.1) as usize] = *c;
            sy.1 += 1;
        }
        for sy in self.sorted_y.iter_mut() {
            let (s, n) = (sy.0 as usize, sy.1 as usize);
            if n <= 1 {
                continue;
            }
            let row = &mut self.sorted_cells[s..s + n];
            if n >= MERGE_MIN_CELLS {
                if let Some(m) = self.acc.merge_row(row) {
                    sy.1 = m as u32;
                    continue;
                }
            }
            row.sort_unstable_by_key(|c| c.x);
        }
        self.sorted = true;
    }

    #[inline(always)]
    pub fn scanline_cells(&self, y: i32) -> &[Cell] {
        let (s, n) = self.sorted_y[(y - self.min_y) as usize];
        &self.sorted_cells[s as usize..(s + n) as usize]
    }
}

/// `clipping_flags` from `agg_clip_liang_barsky.h`.
#[inline(always)]
pub fn clipping_flags(x: f64, y: f64, cb: &RectD) -> u32 {
    (x > cb.x2) as u32 | (((y > cb.y2) as u32) << 1) | (((x < cb.x1) as u32) << 2) | (((y < cb.y1) as u32) << 3)
}

#[inline(always)]
pub fn clipping_flags_y(y: f64, cb: &RectD) -> u32 {
    (((y > cb.y2) as u32) << 1) | (((y < cb.y1) as u32) << 3)
}

/// `rasterizer_sl_clip<ras_conv_dbl>`.
#[derive(Default)]
struct SlClipDbl {
    clip_box: RectD,
    x1: f64,
    y1: f64,
    f1: u32,
    clipping: bool,
    /// (x1, y1) in subpixels, so that a vertex is converted once and not
    /// both as the end of a segment and as the start of the next one.
    sub1: (i32, i32),
}

#[inline(always)]
fn xi(v: f64) -> i32 {
    iround(v * POLY_SUBPIXEL_SCALE as f64)
}

#[inline(always)]
fn mul_div(a: f64, b: f64, c: f64) -> f64 {
    a * b / c
}

impl SlClipDbl {
    fn reset_clipping(&mut self) {
        self.clipping = false;
    }

    fn clip_box(&mut self, x1: f64, y1: f64, x2: f64, y2: f64) {
        self.clip_box = RectD::new(x1, y1, x2, y2);
        self.clip_box.normalize();
        self.clipping = true;
    }

    fn move_to(&mut self, x1: f64, y1: f64) {
        self.x1 = x1;
        self.y1 = y1;
        if self.clipping {
            self.f1 = clipping_flags(x1, y1, &self.clip_box);
        }
        self.sub1 = (xi(x1), xi(y1));
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn line_clip_y(&self, ras: &mut CellsAa, x1: f64, y1: f64, x2: f64, y2: f64, f1: u32, f2: u32) {
        let f1 = f1 & 10;
        let f2 = f2 & 10;
        if (f1 | f2) == 0 {
            // Fully visible
            ras.line(xi(x1), xi(y1), xi(x2), xi(y2));
        } else {
            if f1 == f2 {
                // Invisible by Y
                return;
            }
            let cb = &self.clip_box;
            let mut tx1 = x1;
            let mut ty1 = y1;
            let mut tx2 = x2;
            let mut ty2 = y2;

            if f1 & 8 != 0 {
                tx1 = x1 + mul_div(cb.y1 - y1, x2 - x1, y2 - y1);
                ty1 = cb.y1;
            }
            if f1 & 2 != 0 {
                tx1 = x1 + mul_div(cb.y2 - y1, x2 - x1, y2 - y1);
                ty1 = cb.y2;
            }
            if f2 & 8 != 0 {
                tx2 = x1 + mul_div(cb.y1 - y1, x2 - x1, y2 - y1);
                ty2 = cb.y1;
            }
            if f2 & 2 != 0 {
                tx2 = x1 + mul_div(cb.y2 - y1, x2 - x1, y2 - y1);
                ty2 = cb.y2;
            }
            ras.line(xi(tx1), xi(ty1), xi(tx2), xi(ty2));
        }
    }

    #[inline]
    fn line_to(&mut self, ras: &mut CellsAa, x2: f64, y2: f64) {
        let sub2 = (xi(x2), xi(y2));
        let f2 = if self.clipping { clipping_flags(x2, y2, &self.clip_box) } else { 0 };
        if !self.clipping || (self.f1 | f2) == 0 {
            // Fully visible: most segments of most paths
            ras.line(self.sub1.0, self.sub1.1, sub2.0, sub2.1);
        } else {
            self.line_to_clipped(ras, x2, y2, f2);
        }
        if self.clipping {
            self.f1 = f2;
        }
        self.x1 = x2;
        self.y1 = y2;
        self.sub1 = sub2;
    }

    /// The visible part of a segment with an end outside the clip box.
    fn line_to_clipped(&self, ras: &mut CellsAa, x2: f64, y2: f64, f2: u32) {
        if (self.f1 & 10) == (f2 & 10) && (self.f1 & 10) != 0 {
            // Invisible by Y
            return;
        }

        let x1 = self.x1;
        let y1 = self.y1;
        let f1 = self.f1;
        let cb = self.clip_box;

        match ((f1 & 5) << 1) | (f2 & 5) {
            0 => {
                self.line_clip_y(ras, x1, y1, x2, y2, f1, f2);
            }
            1 => {
                let y3 = y1 + mul_div(cb.x2 - x1, y2 - y1, x2 - x1);
                let f3 = clipping_flags_y(y3, &cb);
                self.line_clip_y(ras, x1, y1, cb.x2, y3, f1, f3);
                self.line_clip_y(ras, cb.x2, y3, cb.x2, y2, f3, f2);
            }
            2 => {
                let y3 = y1 + mul_div(cb.x2 - x1, y2 - y1, x2 - x1);
                let f3 = clipping_flags_y(y3, &cb);
                self.line_clip_y(ras, cb.x2, y1, cb.x2, y3, f1, f3);
                self.line_clip_y(ras, cb.x2, y3, x2, y2, f3, f2);
            }
            3 => {
                self.line_clip_y(ras, cb.x2, y1, cb.x2, y2, f1, f2);
            }
            4 => {
                let y3 = y1 + mul_div(cb.x1 - x1, y2 - y1, x2 - x1);
                let f3 = clipping_flags_y(y3, &cb);
                self.line_clip_y(ras, x1, y1, cb.x1, y3, f1, f3);
                self.line_clip_y(ras, cb.x1, y3, cb.x1, y2, f3, f2);
            }
            6 => {
                let y3 = y1 + mul_div(cb.x2 - x1, y2 - y1, x2 - x1);
                let y4 = y1 + mul_div(cb.x1 - x1, y2 - y1, x2 - x1);
                let f3 = clipping_flags_y(y3, &cb);
                let f4 = clipping_flags_y(y4, &cb);
                self.line_clip_y(ras, cb.x2, y1, cb.x2, y3, f1, f3);
                self.line_clip_y(ras, cb.x2, y3, cb.x1, y4, f3, f4);
                self.line_clip_y(ras, cb.x1, y4, cb.x1, y2, f4, f2);
            }
            8 => {
                let y3 = y1 + mul_div(cb.x1 - x1, y2 - y1, x2 - x1);
                let f3 = clipping_flags_y(y3, &cb);
                self.line_clip_y(ras, cb.x1, y1, cb.x1, y3, f1, f3);
                self.line_clip_y(ras, cb.x1, y3, x2, y2, f3, f2);
            }
            9 => {
                let y3 = y1 + mul_div(cb.x1 - x1, y2 - y1, x2 - x1);
                let y4 = y1 + mul_div(cb.x2 - x1, y2 - y1, x2 - x1);
                let f3 = clipping_flags_y(y3, &cb);
                let f4 = clipping_flags_y(y4, &cb);
                self.line_clip_y(ras, cb.x1, y1, cb.x1, y3, f1, f3);
                self.line_clip_y(ras, cb.x1, y3, cb.x2, y4, f3, f4);
                self.line_clip_y(ras, cb.x2, y4, cb.x2, y2, f4, f2);
            }
            12 => {
                self.line_clip_y(ras, cb.x1, y1, cb.x1, y2, f1, f2);
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FillingRule {
    NonZero,
    EvenOdd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Initial,
    MoveTo,
    LineTo,
    Closed,
}

pub const AA_SHIFT: i32 = 8;
pub const AA_SCALE: i32 = 1 << AA_SHIFT;
pub const AA_MASK: i32 = AA_SCALE - 1;
pub const AA_SCALE2: i32 = AA_SCALE * 2;
pub const AA_MASK2: i32 = AA_SCALE2 - 1;

/// `agg::rasterizer_scanline_aa<agg::rasterizer_sl_clip_dbl>`.
pub struct RasterizerScanlineAa {
    outline: CellsAa,
    clipper: SlClipDbl,
    gamma: [i32; AA_SCALE as usize],
    filling_rule: FillingRule,
    auto_close: bool,
    start_x: f64,
    start_y: f64,
    status: Status,
    scan_y: i32,
    rectilinear: bool,
}

impl Default for RasterizerScanlineAa {
    fn default() -> Self {
        Self::new()
    }
}

impl RasterizerScanlineAa {
    pub fn new() -> Self {
        let mut gamma = [0i32; AA_SCALE as usize];
        for (i, g) in gamma.iter_mut().enumerate() {
            *g = i as i32;
        }
        RasterizerScanlineAa {
            outline: CellsAa::new(),
            clipper: SlClipDbl::default(),
            gamma,
            filling_rule: FillingRule::NonZero,
            auto_close: true,
            start_x: 0.0,
            start_y: 0.0,
            status: Status::Initial,
            scan_y: 0,
            rectilinear: true,
        }
    }

    /// Enable (the default) or disable the row by row sweep of rectilinear
    /// outlines (which gives the same scanlines as the generic sweep).
    pub fn set_rectilinear(&mut self, on: bool) {
        self.rectilinear = on;
    }

    pub fn reset(&mut self) {
        self.outline.reset();
        self.status = Status::Initial;
    }

    pub fn reset_clipping(&mut self) {
        self.reset();
        self.clipper.reset_clipping();
    }

    pub fn clip_box(&mut self, x1: f64, y1: f64, x2: f64, y2: f64) {
        self.reset();
        self.clipper.clip_box(x1, y1, x2, y2);
    }

    pub fn filling_rule(&mut self, r: FillingRule) {
        self.filling_rule = r;
    }

    pub fn gamma_fn<F: Fn(f64) -> f64>(&mut self, f: F) {
        for i in 0..AA_SCALE as usize {
            self.gamma[i] = uround(f(i as f64 / AA_MASK as f64) * AA_MASK as f64) as i32;
        }
    }

    pub fn close_polygon(&mut self) {
        if self.status == Status::LineTo {
            self.clipper.line_to(&mut self.outline, self.start_x, self.start_y);
            self.status = Status::Closed;
        }
    }

    pub fn move_to_d(&mut self, x: f64, y: f64) {
        if self.outline.sorted() {
            self.reset();
        }
        if self.auto_close {
            self.close_polygon();
        }
        self.start_x = x;
        self.start_y = y;
        self.clipper.move_to(x, y);
        self.status = Status::MoveTo;
    }

    pub fn line_to_d(&mut self, x: f64, y: f64) {
        self.clipper.line_to(&mut self.outline, x, y);
        self.status = Status::LineTo;
    }

    #[inline]
    pub fn add_vertex(&mut self, x: f64, y: f64, cmd: u32) {
        if is_move_to(cmd) {
            self.move_to_d(x, y);
        } else if is_vertex(cmd) {
            self.line_to_d(x, y);
        } else if is_close(cmd) {
            self.close_polygon();
        }
    }

    pub fn add_path<V: VertexSource>(&mut self, vs: &mut V) {
        self.add_path_id(vs, 0)
    }

    pub fn add_path_id<V: VertexSource>(&mut self, vs: &mut V, path_id: u32) {
        let mut x = 0.0;
        let mut y = 0.0;
        vs.rewind(path_id);
        if self.outline.sorted() {
            self.reset();
        }
        loop {
            let cmd = vs.vertex(&mut x, &mut y);
            if is_stop(cmd) {
                break;
            }
            self.add_vertex(x, y, cmd);
        }
    }

    /// `add_path` of a path of straight segments (without codes: one
    /// polyline) transformed by *trans*.  Returns false, with nothing added,
    /// if the path has other codes than MOVETO, LINETO and CLOSEPOLY or a
    /// vertex that is not finite when transformed.
    pub fn add_polygon(&mut self, verts: &[[f64; 2]], codes: Option<&[u8]>, trans: &TransAffine) -> bool {
        // Blocks that stay in cache, checked without early exits (which the
        // compiler vectorizes).
        const BLOCK: usize = 256;
        self.reset();
        let mut xy = [[0.0; 2]; BLOCK];
        for (b, verts) in verts.chunks(BLOCK).enumerate() {
            let xy = &mut xy[..verts.len()];
            let mut ok = true;
            for (p, &[x, y]) in xy.iter_mut().zip(verts) {
                let (x, y) = trans.apply(x, y);
                ok &= x.is_finite() & y.is_finite();
                *p = [x, y];
            }
            let codes = codes.map(|codes| &codes[b * BLOCK..][..verts.len()]);
            for &c in codes.unwrap_or_default() {
                ok &= (c == PATH_CMD_MOVE_TO as u8) | (c == PATH_CMD_LINE_TO as u8) | (c == CLOSEPOLY as u8);
            }
            if !ok {
                self.reset();
                return false;
            }
            match codes {
                Some(codes) => {
                    for (&[x, y], &code) in xy.iter().zip(codes) {
                        self.add_vertex(x, y, code as u32);
                    }
                }
                None => {
                    for (i, &[x, y]) in xy.iter().enumerate() {
                        self.add_vertex(x, y, if b + i == 0 { PATH_CMD_MOVE_TO } else { PATH_CMD_LINE_TO });
                    }
                }
            }
        }
        true
    }

    pub fn min_x(&self) -> i32 {
        self.outline.min_x()
    }
    pub fn min_y(&self) -> i32 {
        self.outline.min_y()
    }
    pub fn max_x(&self) -> i32 {
        self.outline.max_x()
    }
    pub fn max_y(&self) -> i32 {
        self.outline.max_y()
    }

    /// Whether rectilinear outlines may be swept row by row: their cells
    /// are those of the generic sweep, but cells that cancel may be merged
    /// differently, which only matters if a zero coverage is visible.
    #[inline(always)]
    fn rectilinear_ok(&self) -> bool {
        self.rectilinear && self.gamma[0] == 0
    }

    pub fn sort(&mut self) {
        if self.auto_close {
            self.close_polygon();
        }
        let r = self.rectilinear_ok();
        self.outline.sort_cells(r);
    }

    pub fn rewind_scanlines(&mut self) -> bool {
        if self.auto_close {
            self.close_polygon();
        }
        let r = self.rectilinear_ok();
        self.outline.sort_cells(r);
        if self.outline.total_cells() == 0 {
            return false;
        }
        self.scan_y = self.outline.min_y();
        if let Some(r) = &self.outline.rect {
            self.scan_y = self.scan_y.max(r.row_lo);
        }
        true
    }

    /// After `sweep_scanline` gave a row: skip the rows that follow it with
    /// the same spans and covers, and return their number.  These are the
    /// rows of a rectilinear outline (`Rectilinear`) up to the next end of a
    /// vertical edge: every edge either crosses all of them from top to
    /// bottom or none of them, so `rectilinear_row` gives them the same
    /// cells.  The next `sweep_scanline` gives the row after them.
    pub fn skip_repeated_rows(&mut self) -> u32 {
        let Some(r) = &self.outline.rect else { return 0 };
        let y = self.scan_y - 1; // the row just swept
        let (bottom, top) = (y << POLY_SUBPIXEL_SHIFT, (y + 1) << POLY_SUBPIXEL_SHIFT);
        // the first row after y where an edge starts or ends
        let mut event = self.outline.max_y().min(r.row_hi) + 1;
        for &(_, lo, hi, _) in &r.segs[..r.n] {
            if lo <= bottom && hi >= top {
                // crosses row y: also the following rows it crosses entirely
                event = event.min(hi >> POLY_SUBPIXEL_SHIFT);
            } else if hi.min(top) - lo.max(bottom) > 0 {
                return 0; // starts or ends in row y
            } else if lo >= top {
                event = event.min(lo >> POLY_SUBPIXEL_SHIFT);
            }
        }
        let n = (event - 1 - y).max(0);
        self.scan_y += n;
        n as u32
    }

    #[inline(always)]
    pub fn calculate_alpha(&self, area: i32) -> u32 {
        let mut cover = area >> (POLY_SUBPIXEL_SHIFT * 2 + 1 - AA_SHIFT);
        if cover < 0 {
            cover = -cover;
        }
        if self.filling_rule == FillingRule::EvenOdd {
            cover &= AA_MASK2;
            if cover > AA_SCALE {
                cover = AA_SCALE2 - cover;
            }
        }
        if cover > AA_MASK {
            cover = AA_MASK;
        }
        self.gamma[cover as usize] as u32
    }

    /// The sweep of one row's cells (sorted by x) into *sl*.
    #[inline(always)]
    fn sweep_cells<S: Scanline>(&self, cells: &[Cell], sl: &mut S) {
        let num = cells.len();
        let mut i = 0usize;
        let mut cover: i32 = 0;

        while i < num {
            let cur = cells[i];
            let mut x = cur.x;
            let mut area = cur.area;
            cover = cover.wrapping_add(cur.cover);
            i += 1;
            // accumulate all cells with the same X
            while i < num {
                let c = cells[i];
                if c.x != x {
                    break;
                }
                area = area.wrapping_add(c.area);
                cover = cover.wrapping_add(c.cover);
                i += 1;
            }

            if area != 0 {
                let alpha = self.calculate_alpha((cover << (POLY_SUBPIXEL_SHIFT + 1)).wrapping_sub(area));
                if alpha != 0 {
                    sl.add_cell(x, alpha);
                }
                x += 1;
            }

            if i < num && cells[i].x > x {
                let alpha = self.calculate_alpha(cover << (POLY_SUBPIXEL_SHIFT + 1));
                if alpha != 0 {
                    sl.add_span(x, (cells[i].x - x) as u32, alpha);
                }
            }
        }
    }

    pub fn sweep_scanline<S: Scanline>(&mut self, sl: &mut S) -> bool {
        if let Some(r) = self.outline.rect {
            if r.empty {
                return false; // every cell cancels: no spans
            }
            let last = self.outline.max_y().min(r.row_hi);
            let mut cells = [Cell::INITIAL; PENDING];
            loop {
                if self.scan_y > last {
                    return false;
                }
                sl.reset_spans();
                let n = CellsAa::rectilinear_row(&r, self.scan_y, &mut cells);
                self.sweep_cells(&cells[..n], sl);
                if sl.num_spans() != 0 {
                    break;
                }
                self.scan_y += 1;
            }
            sl.finalize(self.scan_y);
            self.scan_y += 1;
            return true;
        }
        loop {
            if self.scan_y > self.outline.max_y() {
                return false;
            }
            sl.reset_spans();
            let cells = self.outline.scanline_cells(self.scan_y);
            self.sweep_cells(cells, sl);
            if sl.num_spans() != 0 {
                break;
            }
            self.scan_y += 1;
        }
        sl.finalize(self.scan_y);
        self.scan_y += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::basics::PathStorage;
    use super::super::scanline::{ScanlineBin, ScanlineP8, ScanlineSpans, ScanlineU8};
    use super::super::stroke::{conv_stroke, LineCap, LineJoin};
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.next()
        }
        /// A coordinate: often on (half) pixels, sometimes tiny offsets.
        fn coord(&mut self, a: f64, b: f64) -> f64 {
            match (self.next() * 4.0) as u32 {
                0 => self.range(a, b).floor(),
                1 => self.range(a, b).floor() + 0.5,
                2 => self.range(a, b).floor() + self.range(0.0, 1.0 / 128.0),
                _ => self.range(a, b),
            }
        }
    }

    type Rows = Vec<(i32, Vec<(i32, i32, Vec<u8>)>)>;

    thread_local! {
        /// Whether `sweep` skips repeated rows (and repeats them itself).
        static SKIP: StdCell<bool> = const { StdCell::new(false) };
        static SKIPPED: StdCell<usize> = const { StdCell::new(0) };
    }

    fn sweep<S: Scanline + ScanlineSpans>(ras: &mut RasterizerScanlineAa, sl: &mut S) -> Rows {
        let mut rows = Vec::new();
        // (renderers prepare their output only if there are cells)
        rows.push((i32::MIN, vec![(ras.rewind_scanlines() as i32, 0, vec![])]));
        if ras.rewind_scanlines() {
            sl.reset(ras.min_x(), ras.max_x());
            while ras.sweep_scanline(sl) {
                let covers = sl.covers();
                let spans: Vec<(i32, i32, Vec<u8>)> = sl
                    .spans()
                    .iter()
                    .map(|s| {
                        let n = if s.len < 0 { 1 } else { s.len as usize };
                        let c = covers.get(s.cover_idx as usize..s.cover_idx as usize + n);
                        (s.x, s.len, c.map(|c| c.to_vec()).unwrap_or_else(|| vec![255; n]))
                    })
                    .collect();
                rows.push((sl.y(), spans.clone()));
                if SKIP.with(|c| c.get()) {
                    let n = ras.skip_repeated_rows();
                    SKIPPED.with(|c| c.set(c.get() + n as usize));
                    for k in 1..=n as i32 {
                        rows.push((sl.y() + k, spans.clone()));
                    }
                }
            }
        }
        rows
    }

    /// Per-pixel coverage of the rows (spans of equal coverage may be split
    /// differently: they render identically).
    fn pixels(rows: &Rows) -> Vec<(i32, i32, u8)> {
        let mut px = vec![(rows[0].0, rows[0].1[0].0, 0)];
        for (y, spans) in &rows[1..] {
            for (x, len, covers) in spans {
                if *len < 0 {
                    for k in 0..(-len) {
                        px.push((*y, x + k, covers[0]));
                    }
                } else {
                    for k in 0..*len {
                        px.push((*y, x + k, covers[k as usize]));
                    }
                }
            }
        }
        px
    }

    use std::cell::Cell as StdCell;
    thread_local! {
        static RECTILINEAR: StdCell<usize> = const { StdCell::new(0) };
        static NONEMPTY: StdCell<usize> = const { StdCell::new(0) };
    }

    fn render(path: &mut dyn FnMut(&mut RasterizerScanlineAa), clip: Option<[f64; 4]>, rule: FillingRule, on: bool, kind: u32) -> Rows {
        let mut ras = RasterizerScanlineAa::new();
        ras.set_rectilinear(on);
        ras.filling_rule(rule);
        ras.reset_clipping();
        if let Some([x1, y1, x2, y2]) = clip {
            ras.clip_box(x1, y1, x2, y2);
        }
        path(&mut ras);
        let rows = match kind {
            0 => sweep(&mut ras, &mut ScanlineP8::new()),
            1 => sweep(&mut ras, &mut ScanlineU8::new(None)),
            _ => sweep(&mut ras, &mut ScanlineBin::new()),
        };
        if on && ras.outline.rect.is_some() {
            RECTILINEAR.with(|c| c.set(c.get() + 1));
            if rows.len() > 1 {
                NONEMPTY.with(|c| c.set(c.get() + 1));
            }
        }
        rows
    }

    fn check(rng: &mut Lcg, mut path: impl FnMut(&mut RasterizerScanlineAa)) {
        let clip = if rng.next() < 0.5 {
            Some([rng.coord(-5.0, 30.0), rng.coord(-5.0, 30.0), rng.coord(-5.0, 60.0), rng.coord(-5.0, 60.0)])
        } else {
            None
        };
        let rule = if rng.next() < 0.5 { FillingRule::NonZero } else { FillingRule::EvenOdd };
        let kind = (rng.next() * 3.0) as u32;
        let a = render(&mut path, clip, rule, false, kind);
        let b = render(&mut path, clip, rule, true, kind);
        assert_eq!(pixels(&a), pixels(&b), "clip {clip:?} rule {rule:?} kind {kind}");
        assert_eq!(a.iter().map(|r| r.0).collect::<Vec<_>>(), b.iter().map(|r| r.0).collect::<Vec<_>>());
        // rows skipped as repeated are the rows swept one by one
        SKIP.with(|c| c.set(true));
        let c = render(&mut path, clip, rule, true, kind);
        SKIP.with(|c| c.set(false));
        assert_eq!(b, c, "clip {clip:?} rule {rule:?} kind {kind}");
    }

    fn polygon(pts: &[(f64, f64)], close: bool) -> PathStorage {
        let mut p = PathStorage::new();
        for (i, &(x, y)) in pts.iter().enumerate() {
            if i == 0 {
                p.move_to(x, y)
            } else {
                p.line_to(x, y)
            }
        }
        if close {
            p.close_polygon();
        }
        p
    }

    /// Cells summed by x, in order of x: what `sweep_cells` acts on.
    fn summed(cells: &[Cell]) -> Vec<(i32, i32, i32)> {
        let mut v: Vec<Cell> = cells.to_vec();
        v.sort_by_key(|c| c.x);
        let mut out: Vec<(i32, i32, i32)> = Vec::new();
        for c in v {
            match out.last_mut() {
                Some(l) if l.0 == c.x => {
                    l.1 = l.1.wrapping_add(c.cover);
                    l.2 = l.2.wrapping_add(c.area);
                }
                _ => out.push((c.x, c.cover, c.area)),
            }
        }
        out
    }

    #[test]
    fn row_merge_matches_sort() {
        let mut rng = Lcg(20261213);
        let mut acc = RowAccumulator::default();
        let (mut merged, mut declined) = (0, 0);
        for _ in 0..20000 {
            let n = 1 + (rng.next() * 300.0) as usize;
            let lo = rng.range(-1000.0, 1000.0) as i32;
            let width = 1 + (rng.next() * n as f64 * 6.0) as i32;
            let mut row: Vec<Cell> = (0..n)
                .map(|_| {
                    let x = lo + (rng.next() * width as f64) as i32;
                    let cover = rng.range(-300.0, 300.0) as i32;
                    // some contributions cancel exactly, some overflow
                    let area = match (rng.next() * 3.0) as u32 {
                        0 => -cover * 2,
                        1 => (rng.next() * u32::MAX as f64) as u32 as i32,
                        _ => rng.range(-512.0, 512.0) as i32,
                    };
                    Cell { x, y: 7, cover, area }
                })
                .collect();
            let want = summed(&row);
            let before: Vec<(i32, i32, i32)> = row.iter().map(|c| (c.x, c.cover, c.area)).collect();
            match acc.merge_row(&mut row) {
                Some(m) => {
                    merged += 1;
                    let got: Vec<(i32, i32, i32)> = row[..m].iter().map(|c| (c.x, c.cover, c.area)).collect();
                    assert_eq!(got, want);
                    assert!(row[..m].iter().all(|c| c.y == 7));
                }
                None => {
                    declined += 1;
                    let after: Vec<(i32, i32, i32)> = row.iter().map(|c| (c.x, c.cover, c.area)).collect();
                    assert_eq!(after, before);
                }
            }
        }
        assert!(merged > 5000 && declined > 2000, "{merged} merged, {declined} declined");
    }

    #[test]
    fn dense_rows_render_as_sorted() {
        // Many edges crossing the same rows (merged rows) against the same
        // path drawn per edge in random order.  A path with many short
        // edges per row: a jagged polygon and a stroked polyline.
        let mut rng = Lcg(77);
        for round in 0..200 {
            let n = 50 + (rng.next() * 400.0) as usize;
            let pts: Vec<(f64, f64)> = (0..n)
                .map(|k| (k as f64 * rng.range(0.05, 0.6), rng.coord(0.0, 40.0)))
                .collect();
            let rule = if round % 2 == 0 { FillingRule::NonZero } else { FillingRule::EvenOdd };
            let draw = |ras: &mut RasterizerScanlineAa| {
                if round % 3 == 0 {
                    let mut s = conv_stroke(polygon(&pts, false));
                    s.generator.width(1.5);
                    ras.add_path(&mut s)
                } else {
                    ras.add_path(&mut polygon(&pts, true))
                }
            };
            let mut ras = RasterizerScanlineAa::new();
            ras.filling_rule(rule);
            draw(&mut ras);
            let rows = sweep(&mut ras, &mut ScanlineU8::new(None));
            // reference: the same cells, each row summed after a plain sort
            let mut ras = RasterizerScanlineAa::new();
            ras.filling_rule(rule);
            draw(&mut ras);
            assert!(ras.rewind_scanlines());
            let mut want = Vec::new();
            let mut sl = ScanlineU8::new(None);
            sl.reset(ras.min_x(), ras.max_x());
            for y in ras.min_y()..=ras.max_y() {
                // the row's raw cells, sorted by x and not merged
                let mut cells: Vec<Cell> = ras.outline.cells.iter().copied().filter(|c| c.y == y).collect();
                cells.sort_by_key(|c| c.x);
                if ras.outline.scanline_cells(y).len() < cells.len() {
                    MERGED_ROWS.with(|c| c.set(c.get() + 1));
                }
                sl.reset_spans();
                ras.sweep_cells(&cells, &mut sl);
                if sl.num_spans() > 0 {
                    sl.finalize(y);
                    let covers = sl.covers();
                    let spans: Vec<(i32, i32, Vec<u8>)> = sl
                        .spans()
                        .iter()
                        .map(|s| {
                            let n = if s.len < 0 { 1 } else { s.len as usize };
                            let c = covers.get(s.cover_idx as usize..s.cover_idx as usize + n);
                            (s.x, s.len, c.map(|c| c.to_vec()).unwrap_or_else(|| vec![255; n]))
                        })
                        .collect();
                    want.push((y, spans));
                }
            }
            assert_eq!(rows[1..].to_vec(), want, "round {round}");
        }
        let merged = MERGED_ROWS.with(|c| c.get());
        assert!(merged > 2000, "{merged} merged rows");
    }

    thread_local! {
        static MERGED_ROWS: StdCell<usize> = const { StdCell::new(0) };
    }

    /// Random points at steps of up to *step* pixels, in and around 0..40.
    fn walk(rng: &mut Lcg, n: usize, step: f64) -> Vec<[f64; 2]> {
        let (mut x, mut y) = (rng.coord(0.0, 40.0), rng.coord(0.0, 40.0));
        (0..n)
            .map(|_| {
                x = (x + rng.range(-step, step)).clamp(-10.0, 50.0);
                y = (y + rng.range(-step, step)).clamp(-10.0, 50.0);
                [x, y]
            })
            .collect()
    }

    #[test]
    fn segments_within_a_cell_match_line_cells() {
        let mut rng = Lcg(20261222);
        let mut within = 0;
        for round in 0..300 {
            let step = [0.02, 0.3, 2.0][round % 3];
            let pts: Vec<(i32, i32)> = walk(&mut rng, 600, step).iter().map(|p| (xi(p[0]), xi(p[1]))).collect();
            let (mut a, mut b) = (CellsAa::new(), CellsAa::new());
            a.flush_pending();
            for w in pts.windows(2) {
                let ((x1, y1), (x2, y2)) = (w[0], w[1]);
                within += (x1 >> 8 == x2 >> 8 && y1 >> 8 == y2 >> 8) as usize;
                a.line(x1, y1, x2, y2);
                b.line_cells(x1, y1, x2, y2);
            }
            a.add_curr_cell();
            b.add_curr_cell();
            let cells = |c: &CellsAa| c.cells.iter().map(|c| (c.x, c.y, c.cover, c.area)).collect::<Vec<_>>();
            assert_eq!(cells(&a), cells(&b), "round {round}");
            assert_eq!((a.min_x, a.min_y, a.max_x, a.max_y), (b.min_x, b.min_y, b.max_x, b.max_y));
        }
        assert!(within > 50000, "{within} segments within a cell");
    }

    #[test]
    fn add_polygon_matches_add_path() {
        let mut rng = Lcg(1222);
        let trans = TransAffine { sx: 1.25, shy: 0.125, shx: -0.25, sy: -0.75, tx: 3.0, ty: 31.0 };
        for round in 0..300 {
            // (block boundaries are at multiples of 256)
            let n = [255, 256, 257, 700, 1500][round % 5];
            let pts = walk(&mut rng, n, [0.05, 0.5, 8.0][round % 3]);
            // several closed polygons, or one polyline without codes
            let codes: Option<Vec<u8>> = (round % 4 != 0).then(|| {
                let mut codes = vec![PATH_CMD_LINE_TO as u8; n];
                let mut i = 0;
                while i < n {
                    codes[i] = PATH_CMD_MOVE_TO as u8;
                    i += 3 + (rng.next() * 300.0) as usize;
                    if i <= n {
                        codes[i - 1] = CLOSEPOLY as u8;
                    }
                }
                codes
            });
            let clip = (round % 2 == 0).then_some([4.0, 5.0, 30.0, 28.5]);
            let rule = if round % 7 < 4 { FillingRule::NonZero } else { FillingRule::EvenOdd };
            let mut source = PathStorage::new();
            for (i, &[x, y]) in pts.iter().enumerate() {
                let (x, y) = trans.apply(x, y);
                match codes.as_ref().map_or(if i == 0 { PATH_CMD_MOVE_TO } else { PATH_CMD_LINE_TO }, |c| c[i] as u32) {
                    PATH_CMD_MOVE_TO => source.move_to(x, y),
                    PATH_CMD_LINE_TO => source.line_to(x, y),
                    _ => source.close_polygon(),
                }
            }
            let want = render(&mut |ras| ras.add_path(&mut source), clip, rule, true, 0);
            let got = render(&mut |ras| assert!(ras.add_polygon(&pts, codes.as_deref(), &trans)), clip, rule, true, 0);
            assert_eq!(got, want, "round {round}");

            // declined, with nothing added
            let mut bad = pts.clone();
            bad[n - 1][round % 2] = [f64::NAN, f64::INFINITY][round % 2];
            let curve = vec![PATH_CMD_CURVE3 as u8; n];
            for (pts, codes) in [(&bad, codes.as_deref()), (&pts, Some(&curve[..]))] {
                let rows = render(&mut |ras| assert!(!ras.add_polygon(pts, codes, &trans)), clip, rule, true, 0);
                assert_eq!(rows.len(), 1);
            }
        }
    }

    #[test]
    fn rectilinear_sweep_matches_generic() {
        let mut rng = Lcg(20261031);
        for _ in 0..20000 {
            let (x0, y0) = (rng.coord(-10.0, 50.0), rng.coord(-10.0, 50.0));
            let (w, h) = match (rng.next() * 3.0) as u32 {
                0 => (rng.range(-0.05, 0.05), rng.range(-60.0, 60.0)),
                1 => (rng.range(-60.0, 60.0), rng.range(-0.05, 0.05)),
                _ => (rng.coord(-30.0, 30.0), rng.coord(-30.0, 30.0)),
            };
            let (x1, y1) = (x0 + w, y0 + h);
            let close = rng.next() < 0.7;
            let ccw = rng.next() < 0.5;
            let mut pts = vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
            if ccw {
                pts.reverse();
            }
            if rng.next() < 0.3 {
                pts.push(pts[0]); // explicitly repeated start
            }
            let shape = (rng.next() * 4.0) as u32;
            match shape {
                0 | 1 => check(&mut rng, |ras| ras.add_path(&mut polygon(&pts, close))),
                2 => {
                    // a stroked rectangle (miter joins keep it rectilinear)
                    let lw = if rng.next() < 0.2 { 0.0 } else { rng.range(0.1, 6.0) };
                    let join = [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel][(rng.next() * 3.0) as usize];
                    let cap = [LineCap::Butt, LineCap::Round, LineCap::Square][(rng.next() * 3.0) as usize];
                    let closed = rng.next() < 0.8;
                    check(&mut rng, |ras| {
                        let mut s = conv_stroke(polygon(&pts, closed));
                        s.generator.width(lw);
                        s.generator.miter_limit(lw);
                        s.generator.line_join(join);
                        s.generator.line_cap(cap);
                        ras.add_path(&mut s)
                    })
                }
                _ => {
                    // L-shapes, staircases and general polygons
                    let n = 3 + (rng.next() * 10.0) as usize;
                    let rectilinear = rng.next() < 0.7;
                    let mut p = vec![(x0, y0)];
                    for k in 1..n {
                        let (px, py) = p[k - 1];
                        p.push(if !rectilinear {
                            (rng.coord(-10.0, 50.0), rng.coord(-10.0, 50.0))
                        } else if k % 2 == 1 {
                            (rng.coord(-10.0, 50.0), py)
                        } else {
                            (px, rng.coord(-10.0, 50.0))
                        });
                    }
                    check(&mut rng, |ras| ras.add_path(&mut polygon(&p, close)))
                }
            }
        }
        let (r, n) = (RECTILINEAR.with(|c| c.get()), NONEMPTY.with(|c| c.get()));
        let skipped = SKIPPED.with(|c| c.get());
        eprintln!("rectilinear sweeps: {r} ({n} with coverage), {skipped} repeated rows skipped");
        assert!(r > 12000 && n > 6000 && skipped > 20000);
    }
}
