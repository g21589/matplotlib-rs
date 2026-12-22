//! Lines, markers and glyphs that are rasterized once and drawn many times
//! (the ticks of an axis with very many of them: see `mpl::mass_ticks`).
//!
//! The rasterizer works in 1/256 pixel, so a line moved by whole pixels
//! covers the pixels it then reaches by just as much.  And blending is done
//! pixel by pixel: where the blends of a pixel are known in order, folding
//! them into it gives what drawing them one after the other does.

use super::*;

/// (x0, y0, x1, y1) in buffer pixels, the end excluded.
pub type Rect = (i32, i32, i32, i32);

/// The pixels a stroked line covers, in the buffer.
#[derive(Clone, Debug)]
pub struct CoverStamp {
    color: Rgba8,
    /// (first row, end row, runs of coverage as (first column, covers)):
    /// rows in order, the same all along
    rows: Vec<(i32, i32, Vec<(i32, Vec<u8>)>)>,
}

impl CoverStamp {
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The longest range of rows (of a *vertical* line) or columns over which
    /// the line covers the same pixels of each, if it is at least 8 long.
    pub fn interior_range(&self, vertical: bool) -> Option<(i32, i32)> {
        let range = if vertical {
            self.rows.iter().map(|r| (r.0, r.1)).max_by_key(|r| r.1 - r.0)?
        } else {
            let x0 = self.rows.iter().flat_map(|r| &r.2).map(|r| r.0).min()?;
            let x1 = self.rows.iter().flat_map(|r| &r.2).map(|r| r.0 + r.1.len() as i32).max()?;
            let column = |x| self.rows.iter().map(|r| cover_at(&r.2, x)).collect::<Vec<u8>>();
            let (mut best, mut start) = ((x0, x0), x0);
            let mut last = column(x0);
            for x in x0 + 1..=x1 {
                let next = if x < x1 { column(x) } else { Vec::new() };
                if next != last {
                    if x - start > best.1 - best.0 {
                        best = (start, x);
                    }
                    (start, last) = (x, next);
                }
            }
            best
        };
        (range.1 - range.0 >= 8).then_some(range)
    }

    /// (offset, alpha) of the pixels covered across the line, where it is the
    /// same all along: in row or column *at*.
    fn profile(&self, vertical: bool, at: i32) -> Vec<(i32, u8)> {
        let mut out = Vec::new();
        for (y0, y1, runs) in &self.rows {
            if vertical {
                if (*y0..*y1).contains(&at) {
                    out.extend(runs.iter().flat_map(|(x, covers)| (*x..).zip(covers.iter().copied())));
                }
            } else {
                let cover = cover_at(runs, at);
                out.extend((*y0..*y1).map(|y| (y, cover)));
            }
        }
        out.iter_mut().for_each(|(_, v)| *v = mult_cover(self.color.a, *v));
        out.retain(|&(_, alpha)| alpha != 0);
        out
    }
}

fn cover_at(runs: &[(i32, Vec<u8>)], x: i32) -> u8 {
    runs.iter().find_map(|(x0, covers)| covers.get(usize::try_from(x - x0).ok()?).copied()).unwrap_or(0)
}

/// Blends colours into single pixels, as the pixel format does.
struct Folder<'a> {
    colors: &'a [Rgba8],
    /// the constants of a blend into an opaque pixel, by colour and alpha
    opaque: Vec<[Option<(u32, u32, u32, u32, u64)>; 256]>,
    recip: Recip,
}

impl<'a> Folder<'a> {
    fn new(colors: &'a [Rgba8]) -> Folder<'a> {
        Folder { colors, opaque: vec![[None; 256]; colors.len()], recip: Recip::new() }
    }

    /// The pixel *p* after *blends*, each an index into the colours and an
    /// alpha (that of the colour times the coverage).
    fn fold(&mut self, mut p: [u8; 4], blends: &[(u8, u8)]) -> [u8; 4] {
        // (nothing before the last opaque one shows)
        let solid = |&(c, alpha): &(u8, u8)| alpha == 255 && self.colors[c as usize].a == 255;
        let first = blends.iter().rposition(solid).unwrap_or(0);
        for &(i, alpha) in &blends[first..] {
            let c = &self.colors[i as usize];
            if alpha == 255 && c.a == 255 {
                p = [c.r, c.g, c.b, 255];
            } else if p[3] == 255 {
                let (r, g, b, k, m) = *self.opaque[i as usize][alpha as usize].get_or_insert_with(|| opaque_blend_constants(c, alpha));
                p[0] = quotient(r + u32::from(p[0]) * k, m);
                p[1] = quotient(g + u32::from(p[1]) * k, m);
                p[2] = quotient(b + u32::from(p[2]) * k, m);
            } else {
                blend_pix_plain(&mut p, c.r, c.g, c.b, alpha, &mut self.recip);
            }
        }
        p
    }
}

impl MarkerStamp {
    /// The pixels the marker covers when it is drawn at (0, 0).
    pub fn bounds(&self) -> Option<Rect> {
        let parts = self.fill.iter().map(|f| &f.0).chain([&self.stroke]);
        parts.filter(|s| !s.scanlines.is_empty()).map(|s| (s.min_x, s.min_y, s.max_x + 1, s.max_y + 1)).reduce(|a, b| {
            (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3))
        })
    }
}

impl RendererAgg {
    /// Where `draw_path` puts a point: buffer coordinates, not snapped.
    pub fn agg_point(&self, trans: &TransAffine, point: [f64; 2]) -> (f64, f64) {
        let [mut x, mut y] = point;
        Self::path_trans(trans, self.height).transform(&mut x, &mut y);
        (x, y)
    }

    /// The pixel `draw_markers` draws the marker of a point at.
    pub fn marker_position(&self, trans: &TransAffine, point: [f64; 2]) -> (i32, i32) {
        let [mut x, mut y] = point;
        Self::marker_points_trans(trans, self.height).transform(&mut x, &mut y);
        (x.floor() as i32, y.floor() as i32)
    }

    /// The pixels `draw_path` can draw on with the clip rectangle *cliprect*
    /// (as `set_clipbox_ras` sets it).
    pub fn clip_buffer_rect(&self, cliprect: Option<[f64; 4]>) -> Rect {
        let (w, h) = (self.width as i32, self.height as i32);
        match cliprect {
            Some([x1, y1, x2, y2]) if x1 != 0.0 || y1 != 0.0 || x2 != 0.0 || y2 != 0.0 => {
                let row = |y: f64| (f64::from(h) - y + 0.5).floor() as i32;
                let xa = ((x1 + 0.5).floor() as i32).max(0);
                let xb = ((x2 + 0.5).floor() as i32).min(w);
                let (ya, yb) = (row(y2).max(0), row(y1).min(h));
                (xa.min(xb), ya.min(yb), xa.max(xb), ya.max(yb))
            }
            _ => (0, 0, w, h),
        }
    }

    /// The pixels `draw_markers` can draw on with the clip rectangle
    /// *cliprect* (as `set_clipbox_rb` sets it).
    pub fn marker_clip_rect(&self, cliprect: Option<[f64; 4]>) -> Rect {
        let (w, h) = (self.width as i32, self.height as i32);
        match cliprect {
            Some([x1, y1, x2, y2]) if x1 != 0.0 || y1 != 0.0 || x2 != 0.0 || y2 != 0.0 => {
                let row = |y: f64| (f64::from(h) - y + 0.5).floor() as i32;
                let xa = ((x1 + 0.5).floor() as i32).max(0);
                let xb = ((x2 + 0.5).floor() as i32).min(w);
                let (ya, yb) = (row(y1).max(0), row(y2).min(h));
                // (`RendererBase::clip_box` takes the ends as included)
                (xa.min(xb).max(0), ya.min(yb).max(0), (xa.max(xb) + 1).min(w), (ya.max(yb) + 1).min(h))
            }
            _ => (0, 0, w, h),
        }
    }

    /// The stamp of the stroke that `draw_path` draws for the line between
    /// two points; None for what it does not draw as a plain stroke.
    pub fn record_cover_stamp(&self, gc: &Gc, line: &[[f64; 2]; 2], trans: &TransAffine) -> Option<CoverStamp> {
        if !Self::can_batch(gc) {
            return None;
        }
        let (w, h, dpi) = (self.width, self.height, self.dpi);
        let mut worker = PathWorker::new();
        worker.ras.reset_clipping();
        Self::set_clipbox_ras(&mut worker.ras, gc.cliprect_d(), w, h);
        let source = SlicePath::new(line, None);
        let mut path = path_pipeline(source, 2, false, false, 0.0, Self::path_trans(trans, h), true, gc, dpi, w, h);
        let mut out = RecordedPath::default();
        worker.record(&mut path, Face::None, gc, dpi, &mut out);
        let color = out.stroke?;
        let rec = &out.stroke_rows;
        let mut rows: Vec<(i32, i32, Vec<(i32, Vec<u8>)>)> = Vec::new();
        for &(y, first, n, repeat) in &rec.rows {
            let runs = rec.spans[first as usize..(first + n) as usize].iter().map(|s| {
                let covers = &rec.covers[s.cover_idx as usize..];
                let len = s.len.unsigned_abs() as usize;
                let covers = match s.len {
                    _ if !out.isaa => vec![255; len],
                    ..0 => vec![covers[0]; len],
                    _ => covers[..len].to_vec(),
                };
                (s.x, covers)
            });
            let runs: Vec<_> = runs.collect();
            let end = y + repeat as i32 + 1;
            match rows.last_mut() {
                Some(last) if last.1 == y && last.2 == runs => last.1 = end,
                _ => rows.push((y, end, runs)),
            }
        }
        Some(CoverStamp { color, rows })
    }

    /// Draw *stamp*, moved by whole pixels, on the pixels of *clip* (which
    /// lies inside the canvas).
    pub fn apply_cover_stamp(&mut self, stamp: &CoverStamp, (dx, dy): (i32, i32), clip: Rect) {
        let pixf = self.canvas.px();
        for (y0, y1, runs) in &stamp.rows {
            for y in (y0 + dy).max(clip.1)..(y1 + dy).min(clip.3) {
                for (x, covers) in runs {
                    let x = x + dx;
                    let (a, b) = (x.max(clip.0), (x + covers.len() as i32).min(clip.2));
                    if a < b {
                        pixf.blend_solid_hspan(a, y, (b - a) as u32, &stamp.color, &covers[(a - x) as usize..(b - x) as usize]);
                    }
                }
            }
        }
    }

    /// Draw many vertical or horizontal lines, given as a stamp and how far
    /// to move it across, on the rows (columns) *along* of *clip*: a range
    /// inside the `interior_range` of all stamps.
    pub fn apply_parallel_stamps(&mut self, lines: &[(&CoverStamp, i32)], vertical: bool, clip: Rect, along: (i32, i32)) {
        let (across, along) = if vertical {
            ((clip.0, clip.2), (along.0.max(clip.1), along.1.min(clip.3)))
        } else {
            ((clip.1, clip.3), (along.0.max(clip.0), along.1.min(clip.2)))
        };
        if across.0 >= across.1 || along.0 >= along.1 {
            return;
        }
        let mut stamps: Vec<&CoverStamp> = Vec::new();
        let mut profiles = Vec::new();
        let mut blends: Vec<Vec<(u8, u8)>> = vec![Vec::new(); (across.1 - across.0) as usize];
        for &(stamp, offset) in lines {
            let i = stamps.iter().position(|s| std::ptr::eq(*s, stamp)).unwrap_or_else(|| {
                stamps.push(stamp);
                profiles.push(stamp.profile(vertical, along.0));
                stamps.len() - 1
            });
            for &(at, alpha) in &profiles[i] {
                if (across.0..across.1).contains(&(at + offset)) {
                    blends[(at + offset - across.0) as usize].push((i as u8, alpha));
                }
            }
        }
        let colors: Vec<Rgba8> = stamps.iter().map(|s| s.color).collect();
        let mut folder = Folder::new(&colors);
        let stride = self.width as usize * 4;
        let buf = &mut self.canvas.px().buf;
        let n = (along.1 - along.0) as usize;
        if vertical {
            // Neighbouring rows are mostly equal: draw the first of them.
            let (a, b) = (across.0 as usize * 4, across.1 as usize * 4);
            let mut before = Vec::new();
            for y in along.0 as usize..along.1 as usize {
                let (above, rows) = buf.split_at_mut(y * stride);
                let row = &mut rows[a..b];
                if row == &before[..] {
                    row.copy_from_slice(&above[(y - 1) * stride + a..(y - 1) * stride + b]);
                    continue;
                }
                before.clear();
                before.extend_from_slice(row);
                for (p, blends) in row.as_chunks_mut::<4>().0.iter_mut().zip(&blends) {
                    *p = folder.fold(*p, blends);
                }
            }
        } else {
            for (y, blends) in (across.0 as usize..).zip(&blends) {
                if blends.is_empty() {
                    continue;
                }
                let row = &mut buf[y * stride + along.0 as usize * 4..][..n * 4];
                let mut last = None;
                for p in row.as_chunks_mut::<4>().0 {
                    let out = match last {
                        Some((before, after)) if before == *p => after,
                        _ => folder.fold(*p, blends),
                    };
                    last = Some((*p, out));
                    *p = out;
                }
            }
        }
    }

    /// `draw_markers` of one marker without a clip path.
    pub fn stamp_marker(&mut self, stamp: &MarkerStamp, (dx, dy): (i32, i32), cliprect: Option<[f64; 4]>) {
        if stamp.clipping_rect.hit_test(f64::from(dx), f64::from(dy)) {
            let (w, h) = (self.width, self.height);
            let mut rb = RendererBase::new(self.canvas.px());
            Self::set_clipbox_rb(&mut rb, cliprect.unwrap_or_default(), w, h);
            stamp.render(dx, dy, &mut rb);
        }
    }

    /// Blend `blends[starts[i]..starts[i + 1]]` (indices into *colors* and
    /// alphas), in order, into pixel i of *rect*, counted row by row; *rect*
    /// lies inside the canvas.
    pub fn apply_pixel_blends(&mut self, rect: Rect, starts: &[u32], blends: &[(u8, u8)], colors: &[Rgba8]) {
        if blends.is_empty() {
            return;
        }
        let stride = self.width as usize * 4;
        let (a, b) = (rect.0 as usize * 4, rect.2 as usize * 4);
        let width = (rect.2 - rect.0) as usize;
        let rows = &mut self.canvas.px().buf[rect.1 as usize * stride..rect.3 as usize * stride];
        let threads = if blends.len() < 65536 { 1 } else { crate::pool::threads() };
        let band = ((rect.3 - rect.1) as usize).div_ceil(threads * 2);
        crate::pool::for_each(threads, rows.chunks_mut(band * stride).enumerate().collect(), |(i, rows)| {
            let mut folder = Folder::new(colors);
            for (y, row) in rows.chunks_exact_mut(stride).enumerate() {
                let first = (i * band + y) * width;
                for (p, s) in row[a..b].as_chunks_mut::<4>().0.iter_mut().zip(starts[first..].windows(2)) {
                    if s[0] < s[1] {
                        *p = folder.fold(*p, &blends[s[0] as usize..s[1] as usize]);
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A canvas with opaque, translucent and transparent pixels.
    fn canvas() -> RendererAgg {
        let mut r = RendererAgg::new(60, 50, 100.0);
        for (i, p) in r.px().buf.chunks_exact_mut(4).enumerate() {
            let row = i / 60;
            p.copy_from_slice(&[(row / 9 * 40) as u8, 200, (i % 60 / 20 * 90) as u8, [255, 255, 77, 0][row / 7 % 4]]);
        }
        r
    }

    #[test]
    fn stamped_lines_match_draw_path() {
        let trans = TransAffine::translation(0.0, 0.0);
        let color = |a| Rgba::new(0.7, 0.3, 0.1, a);
        for vertical in [true, false] {
            for (a, linewidth, isaa) in [(1.0, 0.8, true), (0.4, 2.3, true), (0.5, 1.7, false)] {
                let gc = Gc { linewidth, isaa, color: color(a), cliprect: Some([5.0, 4.0, 52.0, 46.0]), ..Gc::default() };
                let size = if vertical { 60.0 } else { 50.0 };
                // (some off the canvas, some on its edges, some twice)
                let at: Vec<f64> = (-8..size as i32 * 3).map(|i| f64::from(i) * 0.37).chain([20.0, 20.0, size]).collect();
                let line = |v: f64| if vertical { [[v, 2.0], [v, 48.0]] } else { [[2.0, v], [58.0, v]] };
                let mut expected = canvas();
                for &v in &at {
                    expected.draw_path(&gc, &MplPath::new(line(v).to_vec(), None), &trans, None);
                }
                let across = |r: &RendererAgg, v: f64| {
                    let (x, y) = r.agg_point(&trans, line(v)[0]);
                    ((if vertical { x } else { y }) + 0.5).floor() as i32
                };
                let mut wide = gc.clone();
                wide.cliprect = Some(if vertical { [0.0, 4.0, 60.0, 46.0] } else { [5.0, 0.0, 52.0, 50.0] });
                let mut r = canvas();
                let stamp = r.record_cover_stamp(&wide, &line(24.0), &trans).unwrap();
                let clip = r.clip_buffer_rect(gc.cliprect);
                let moves: Vec<i32> = at.iter().map(|&v| across(&r, v) - across(&r, 24.0)).collect();
                for &m in &moves {
                    r.apply_cover_stamp(&stamp, if vertical { (m, 0) } else { (0, m) }, clip);
                }
                assert!(r.buffer() == expected.buffer(), "one by one: {vertical} {a}");
                let (lo, hi) = stamp.interior_range(vertical).unwrap();
                assert!(hi - lo > 30);
                let mut r = canvas();
                let lines: Vec<_> = moves.iter().map(|&m| (&stamp, m)).collect();
                r.apply_parallel_stamps(&lines, vertical, clip, (lo, hi));
                for &m in &moves {
                    let (at, ends) = if vertical {
                        ((m, 0), [(clip.0, clip.1, clip.2, lo), (clip.0, hi, clip.2, clip.3)])
                    } else {
                        ((0, m), [(clip.0, clip.1, lo, clip.3), (hi, clip.1, clip.2, clip.3)])
                    };
                    for e in ends {
                        r.apply_cover_stamp(&stamp, at, e);
                    }
                }
                assert!(r.buffer() == expected.buffer(), "together: {vertical} {a}");
            }
        }
    }

    #[test]
    fn pixel_blends_match_blends_one_by_one() {
        let colors = [Rgba8::new(0, 0, 0, 255), Rgba8::new(200, 30, 30, 128), Rgba8::new(20, 20, 200, 90)];
        let (rect, mut state) = ((3, 2, 55, 47), 7u32);
        let mut next = |n: u32| {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) % n
        };
        let (mut starts, mut blends) = (vec![0], Vec::new());
        let mut expected = canvas();
        for y in rect.1..rect.3 {
            for x in rect.0..rect.2 {
                for _ in 0..next(80) {
                    let (c, cover) = (next(3) as u8, next(256) as u8);
                    let color = &colors[c as usize];
                    blends.push((c, mult_cover(color.a, cover)));
                    expected.px().blend_solid_hspan(x, y, 1, color, &[cover]);
                }
                starts.push(blends.len() as u32);
            }
        }
        assert!(blends.len() > 65536);
        let mut r = canvas();
        r.apply_pixel_blends(rect, &starts, &blends, &colors);
        assert!(r.buffer() == expected.buffer());
    }
}
