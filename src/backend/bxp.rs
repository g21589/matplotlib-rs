//! A dense, ordered batch of vertical boxes and whiskers.
//!
//! Path snapping often places both sides of a box in the same display column.
//! These narrow paths differ only in length, position and colour. As in
//! draw_markers, rasterize a prototype in Agg, then replay its coverage.
//! Wider boxes use separate Agg fill and outline stamps to respect alpha.
//! Medians are drawn separately, as bxp places them at a higher zorder.
use super::renderer_agg::{Gc, MplPath, RendererAgg};
use crate::agg::pixfmt::{OpaqueCover, PixfmtRgba32, Rgba, Rgba8};
use crate::agg::stroke::{LineCap, LineJoin};
use crate::agg::TransAffine;

pub(crate) struct VerticalBoxes<'a> {
    pub lo: &'a [f64],
    pub q1: &'a [f64],
    pub q3: &'a [f64],
    pub hi: &'a [f64],
    pub colors: &'a [u8],
    pub palette: &'a [Rgba],
    /// A fixed edge, or None for the colour of the individual box.
    pub edge: Option<Rgba>,
    pub ink: Rgba,
    pub width: f64,
    pub linewidth: f64,
    pub clip: [f64; 4],
    pub transform: TransAffine,
}

/// Rasterize an axis-aligned path with Agg and cache its vertical spans.
/// After snapping, a path at least five pixels high consists of two
/// end regions and an arbitrary number of identical rows. Shorter paths
/// get separate stamps so degenerate sides and joins keep their coverage.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Cover {
    cap: OpaqueCover,
    end: OpaqueCover,
    inner: OpaqueCover,
    middle: OpaqueCover,
}

#[derive(Clone, Copy)]
enum Part {
    Fill,
    Outline,
    Whisker,
}
struct Stamp(Vec<Cover>);

fn rect(l: f64, r: f64, b: f64, t: f64) -> MplPath {
    MplPath::new(vec![[l, b], [r, b], [r, t], [l, t], [l, b], [l, b]], Some(vec![1, 2, 2, 2, 2, 79]))
}
impl Stamp {
    fn new(dpi: f64, linewidth: f64, width: usize, height: usize, part: Part) -> Self {
        let mut scratch = RendererAgg::new(width as u32 + 7, 12, dpi);
        let ink = Rgba::new(0., 0., 0., 1.);
        let top = 9.;
        let bot = top - height as f64;
        let (path, mut gc, face) = match part {
            Part::Whisker => (
                MplPath::new(vec![[3., bot], [3., top]], None),
                Gc { linewidth, cap: LineCap::Square, ..Gc::default() },
                None,
            ),
            Part::Fill | Part::Outline => {
                let fill = matches!(part, Part::Fill);
                let gc = Gc {
                    linewidth,
                    color: if fill { Rgba::default() } else { ink },
                    join: LineJoin::MiterRevert,
                    ..Gc::default()
                };
                (rect(3., 3. + width as f64, bot, top), gc, fill.then_some(ink))
            }
        };
        // A transparent pen would snap the isolated fill to integers.
        // Apply the half-pixel shift of the original, visible odd-width
        // pen to both layers, in display coordinates.
        gc.snap_mode = super::path_converters::SnapMode::False;
        scratch.draw_path(&gc, &path, &TransAffine::translation(0.5, -0.5), face);
        let mut spans = Vec::with_capacity(width + 3);
        for x in 2..width as i32 + 5 {
            let mut v = |y| OpaqueCover::new(scratch.px().pixel(x, y).a);
            spans.push(Cover { cap: v(2), end: v(3), inner: v(4), middle: v(5) });
        }
        Self(spans)
    }

    #[inline(always)]
    fn replay(&self, p: &mut PixfmtRgba32, first: usize, a: usize, b: usize, c: &Rgba8) {
        let stride = p.width as usize * 4;
        if let [l, mid, r] = self.0.as_slice() {
            if l == r && mid.middle.solid() && l.middle == l.inner && mid.inner == mid.middle && b > a {
                let lo = first * stride + a * 4;
                let hi = first * stride + b * 4;
                let endpoints = |buf: &mut [u8], edge: OpaqueCover, center: OpaqueCover, x: usize, y: usize| {
                    for (j, cover) in [edge, center, edge].into_iter().enumerate() {
                        let offset = j * stride;
                        cover.blend(&mut buf[x + offset..x + offset + 4], c);
                        cover.blend(&mut buf[y + offset..y + offset + 4], c);
                    }
                };
                if l.cap != OpaqueCover::default() || mid.cap != OpaqueCover::default() {
                    endpoints(&mut p.buf, l.cap, mid.cap, lo - 4, hi + 4);
                }
                let mut skip = 0;
                if l.end != l.inner || mid.end != mid.inner {
                    endpoints(&mut p.buf, l.end, mid.end, lo, hi);
                    skip = 4;
                }
                let cols = &mut p.buf[lo + skip..hi + 2 * stride + 4 - skip];
                l.middle.stripe(cols.as_chunks_mut::<4>().0, stride / 4, c);
                return;
            }
        }
        for (j, s) in self.0.iter().enumerate() {
            let lo = (first + j) * stride + a * 4;
            let hi = (first + j) * stride + b * 4;
            if s.cap != OpaqueCover::default() {
                s.cap.blend(&mut p.buf[lo - 4..lo], c);
                s.cap.blend(&mut p.buf[hi + 4..hi + 8], c);
            }
            if s.end == s.inner && (s.inner == s.middle || b <= a + 3) && b > a {
                s.end.blend(&mut p.buf[lo..hi + 4], c);
            } else {
                s.end.blend(&mut p.buf[lo..lo + 4], c);
                if b > a {
                    s.end.blend(&mut p.buf[hi..hi + 4], c);
                }
                if s.inner == s.middle && b > a + 1 {
                    s.inner.blend(&mut p.buf[lo + 4..hi], c);
                    continue;
                }
                if b > a + 1 {
                    s.inner.blend(&mut p.buf[lo + 4..lo + 8], c);
                }
                if b > a + 2 {
                    s.inner.blend(&mut p.buf[hi - 4..hi], c);
                }
                if b > a + 3 {
                    s.middle.blend(&mut p.buf[lo + 8..hi - 4], c);
                }
            }
        }
    }
}

struct RectStamp {
    fill: Option<Stamp>,
    outline: Stamp,
}
impl RectStamp {
    fn new(dpi: f64, linewidth: f64, w: usize, h: usize) -> Self {
        // The fill and outline must remain distinct source-over operations.
        Self {
            fill: (w > 0 && h > 0).then(|| Stamp::new(dpi, linewidth, w, h, Part::Fill)),
            outline: Stamp::new(dpi, linewidth, w, h, Part::Outline),
        }
    }
}

/// Keep the current clip transposed while replaying vertical spans, with
/// room for the two anti-aliased edges that may fall outside the clip.
/// Copy back only the interior. The rest of the frame is untouched.
fn transfer<const LOAD: bool>(pix: &mut PixfmtRgba32, work: &mut PixfmtRgba32, left: usize, top: usize) {
    let w = pix.width as usize;
    let (rows, cols) = (work.width as usize, work.height as usize - 3);
    let src = pix.buf.as_chunks_mut::<4>().0;
    let dst = work.buf.as_chunks_mut::<4>().0;
    for block in (0..rows).step_by(16) {
        let end = (block + 16).min(rows);
        for x in 0..cols {
            let start = (x + 1) * rows;
            for y in block..end {
                let cell = (top + y) * w + left + x;
                if LOAD {
                    dst[start + y] = src[cell];
                } else {
                    src[cell] = dst[start + y];
                }
            }
        }
    }
}

impl RendererAgg {
    /// Opaque vertical boxes of equal width at positions 1..=n. Returns
    /// false without touching the buffer when the transforms or bounds
    /// require an unrestricted path collection.
    pub(crate) fn draw_vertical_bxp(&mut self, boxes: &VerticalBoxes<'_>) -> bool {
        let n = boxes.lo.len();
        let tr = boxes.transform;
        let h = self.height as i32;
        let w = self.width as i32;
        let half = boxes.width * 0.5;
        let [x0, y0, x1, y1] = boxes.clip;
        let valid_color = |v: &Rgba| v.a == 1. && [v.r, v.g, v.b].iter().all(|v| (0.0..=1.0).contains(v));
        if n == 0
            || boxes.q1.len() != n
            || boxes.q3.len() != n
            || boxes.hi.len() != n
            || boxes.colors.len() != n
            || !boxes.palette.iter().all(valid_color)
            || !valid_color(&boxes.ink)
            || boxes.edge.as_ref().is_some_and(|edge| !valid_color(edge))
            || !((0.5..1.5).contains(&self.points_to_pixels(boxes.linewidth))
                && tr.sx > 0.
                && tr.sy > 0.
                && tr.shx == 0.
                && tr.shy == 0.
                && half > 0.
                && x0 >= 1.
                && x1 + 1.0 <= w as f64
                && x0 < x1
                && y0 >= 0.
                && y1 <= h as f64
                && y0 < y1)
        {
            return false;
        }
        let left = (x0 + 0.5).floor() as i32;
        let right = (x1 + 0.5).floor() as i32;
        let top = (h as f64 - y1 + 0.5).floor() as i32;
        let bottom = (h as f64 - y0 + 0.5).floor() as i32;
        let yp = |v: f64| v * (-tr.sy) + (h as f64 - tr.ty);
        let xp = |v: f64| v * tr.sx + tr.tx;
        if !(xp(1. - half) >= x0 && xp(n as f64 + half) <= x1) {
            return false;
        }
        let first_y = top as f64 + 1.;
        let last_y = bottom as f64 - 2.;
        for i in 0..n {
            if !(yp(boxes.hi[i]) >= first_y
                && yp(boxes.lo[i]) <= last_y
                && boxes.lo[i] <= boxes.q1[i]
                && boxes.q1[i] <= boxes.q3[i]
                && boxes.q3[i] <= boxes.hi[i])
                || boxes.colors[i] as usize >= boxes.palette.len()
            {
                return false;
            }
        }
        // Check the opacity invariant before the first write, including
        // pixels covered by anti-aliased edges. Source-over leaves it true.
        let buf = self.buffer();
        if right <= left
            || bottom <= top
            || h > i32::MAX / 4
            || (top..bottom).any(|y| {
                let start = (y as usize * w as usize + left as usize) * 4;
                buf[start..start + (right - left) as usize * 4].chunks_exact(4).any(|p| p[3] != 255)
            })
        {
            return false;
        }
        let width = boxes.width * tr.sx;
        if width > 256. {
            return false;
        }
        let dpi = self.dpi;
        let lw = boxes.linewidth;
        let stem = Stamp::new(dpi, lw, 0, 5, Part::Whisker);
        let narrow = Stamp::new(dpi, lw, 0, 5, Part::Outline);
        // At most two distinct snapped widths. Slots also distinguish
        // heights 0..=4 and the shared stamp for every longer box.
        let mut other: Vec<Option<RectStamp>> = (0..6 * (width.ceil() as usize + 2)).map(|_| None).collect();
        let colors: Vec<_> = boxes.palette.iter().map(Rgba::to_rgba8).collect();
        let edge = boxes.edge.map(|c| c.to_rgba8());
        let ink = boxes.ink.to_rgba8();
        let mut rows = PixfmtRgba32::new((bottom - top) as u32, (right - left) as u32 + 3);
        transfer::<true>(self.px(), &mut rows, left as usize, top as usize);
        let x = |v| ((xp(v) + 0.5) as i32 - left) as usize;
        let y = |v| ((yp(v) + 0.5) as i32 - top) as usize;
        for i in 0..n {
            let pos = i as f64 + 1.;
            let xc = x(pos);
            let l = x(pos - half);
            let r = x(pos + half);
            let a = y(boxes.q3[i]);
            let b = y(boxes.q1[i]);
            let color = &colors[boxes.colors[i] as usize];
            let outline = edge.as_ref().unwrap_or(color);
            if l == r {
                if a < b {
                    narrow.replay(&mut rows, l, a, b, outline);
                }
            } else {
                let w = r - l;
                let h = (b - a).min(5);
                let stamp = other[w * 6 + h].get_or_insert_with(|| RectStamp::new(dpi, lw, w, h));
                if let Some(fill) = &stamp.fill {
                    fill.replay(&mut rows, l, a, b, color);
                }
                stamp.outline.replay(&mut rows, l, a, b, outline);
            }
            let low = y(boxes.lo[i]);
            let high = y(boxes.hi[i]);
            if low > b {
                stem.replay(&mut rows, xc, b, low, &ink);
            }
            if high < a {
                stem.replay(&mut rows, xc, high, a, &ink);
            }
        }
        transfer::<false>(self.px(), &mut rows, left as usize, top as usize);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agg::pixfmt::PixFmt;

    #[test]
    fn vertical_batch_against_paths() {
        for (n, width) in [(5, 0.5), (120, 0.5), (1024, 0.25), (8192, 0.5)] {
            let t = TransAffine::new(100.0 / n as f64, 0., 0., 1., 5., 0.);
            let colors: Vec<u8> = (0..n).map(|i| (i % 3) as u8).collect();
            let palette = [Rgba::new(0.5, 0., 1., 1.), Rgba::new(0., 1., 0.2, 1.), Rgba::new(1., 0.25, 0.43, 1.)];
            let lo: Vec<_> = (0..n).map(|i| 15. + ((i * 17) % 9) as f64 * 0.5).collect();
            let q1: Vec<_> = (0..n).map(|i| lo[i] + (i % 9) as f64).collect();
            let q3: Vec<_> = (0..n).map(|i| q1[i] + (i % 20) as f64).collect();
            let hi: Vec<_> = (0..n).map(|i| q3[i] + (i % 7) as f64).collect();
            let mut b = VerticalBoxes {
                lo: &lo,
                q1: &q1,
                q3: &q3,
                hi: &hi,
                colors: &colors,
                palette: &palette,
                edge: None,
                ink: Rgba::new(0.1, 0.2, 0.4, 1.),
                width,
                linewidth: 1.,
                clip: [5., 9., 113., 60.],
                transform: t,
            };
            for dpi in [42., 60., 72., 80., 96., 102., 107.] {
                b.edge = (dpi == 72. || dpi >= 96.).then_some(Rgba::new(0.12, 0.71, 0.44, 1.));
                let new = || {
                    let mut r = RendererAgg::new(120, 64, dpi);
                    for y in 0..64 {
                        r.px().copy_hline(0, y, 120, &Rgba8::new(255, y as u8 * 3, 27, 255));
                    }
                    r
                };
                let mut reference = new();
                let mut result = new();
                let mut bgc = Gc { cliprect: Some(b.clip), join: LineJoin::MiterRevert, ..Gc::default() };
                let wgc = Gc { color: b.ink, cap: LineCap::Square, cliprect: Some(b.clip), ..Gc::default() };
                for i in 0..n {
                    let pos = i as f64 + 1.;
                    let face = palette[colors[i] as usize];
                    bgc.color = b.edge.unwrap_or(face);
                    let p = rect(pos - width / 2., pos + width / 2., q1[i], q3[i]);
                    reference.draw_path(&bgc, &p, &t, Some(face));
                    for (a, z) in [(q1[i], lo[i]), (q3[i], hi[i])] {
                        reference.draw_path(&wgc, &MplPath::new(vec![[pos, a], [pos, z]], None), &t, None);
                    }
                }
                assert!(result.draw_vertical_bxp(&b), "n={n}, dpi={dpi}");
                let diff = reference.buffer().iter().zip(result.buffer()).position(|(u, v)| u != v);
                assert_eq!(diff, None, "n={n}, dpi={dpi}, first mismatch (byte)");
                b.width = -1.;
                assert!(!result.draw_vertical_bxp(&b));
                b.width = width;
                assert_eq!(result.buffer(), reference.buffer());
            }
        }
    }
}
