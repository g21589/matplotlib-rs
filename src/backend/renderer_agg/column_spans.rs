//! Column spans: many small artists accumulated per pixel column.
//!
//! A `ColumnSpan` is one blend of a solid colour with a constant alpha over
//! a vertical run of pixels in one column: exactly what one pixel column of
//! a recorded scanline row (repeated over the rows it covers) blends.  When
//! very many artists overlap in few columns (mass boxplots: tens of boxes
//! per pixel column), drawing them artist by artist re-blends the same
//! pixels hundreds of times.  Instead the spans of all the artists are
//! collected per column in draw order and each column is swept once: between
//! two span ends the sequence of blends a pixel receives is constant, so it
//! is simulated once per distinct initial pixel in the interval (blends
//! before an opaque one are skipped), exactly as the sequential
//! blends would compute it.  No alpha-compositing approximation is involved.

use super::*;

/// One blend over the pixels (col, y0..y1): `blend_pix_plain` of *color*
/// with *alpha*, or a copy of *color* when *alpha* is 255 (which only
/// happens for an opaque colour at full cover, where the sequential
/// renderer also copies).
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnSpan {
    pub col: i32,
    pub y0: i32,
    pub y1: i32,
    pub color: Rgba8,
    pub alpha: u8,
}

/// The column spans of recorded scanlines of one colour, appended to *out*
/// in row order (spans of one column keep their relative order).
fn spans_from_recorded(color: Rgba8, rec: &Recorded, out: &mut Vec<ColumnSpan>) {
    if color.is_transparent() {
        return;
    }
    for &(y, first, n, repeat) in &rec.rows {
        for span in &rec.spans[first as usize..(first + n) as usize] {
            let len = span.len.abs();
            for k in 0..len {
                let cover = if span.len < 0 {
                    rec.covers[span.cover_idx as usize]
                } else {
                    rec.covers[span.cover_idx as usize + k as usize]
                };
                let alpha = mult_cover(color.a, cover);
                if alpha != 0 {
                    out.push(ColumnSpan { col: span.x + k, y0: y, y1: y + repeat as i32 + 1, color, alpha });
                }
            }
        }
    }
}

/// The column spans of a recorded path (face, then stroke).
fn spans_from_recorded_path(rec: &RecordedPath, out: &mut Vec<ColumnSpan>) {
    if let Some(fc) = rec.face {
        spans_from_recorded(fc, &rec.face_rows, out);
    }
    if let Some(ec) = rec.stroke {
        spans_from_recorded(ec, &rec.stroke_rows, out);
    }
}

/// Merge vertically contiguous spans of a column with the same colour and
/// alpha (stable sort by column first, so the order within a column, which
/// is the draw order, is preserved; two spans are only merged when no other
/// span of the column sits between them in that order).
fn merge_column_spans(spans: &mut Vec<ColumnSpan>) {
    spans.sort_by_key(|s| s.col);
    let mut w = 0usize;
    for r in 0..spans.len() {
        let s = spans[r];
        if w > 0 {
            let p = &mut spans[w - 1];
            if p.col == s.col && p.color == s.color && p.alpha == s.alpha && p.y1 == s.y0 {
                p.y1 = s.y1;
                continue;
            }
        }
        spans[w] = s;
        w += 1;
    }
    spans.truncate(w);
}

/// The column spans of stored scanlines of one colour (a marker stamp).
fn spans_from_storage(color: Rgba8, storage: &ScanlineStorage, out: &mut Vec<ColumnSpan>) {
    if color.is_transparent() {
        return;
    }
    for sl in &storage.scanlines {
        for span in &storage.spans[sl.span_start as usize..(sl.span_start + sl.num_spans) as usize] {
            let len = span.len.abs();
            for k in 0..len {
                let cover = if span.len < 0 {
                    storage.covers[span.cover_idx as usize]
                } else {
                    storage.covers[span.cover_idx as usize + k as usize]
                };
                let alpha = mult_cover(color.a, cover);
                if alpha != 0 {
                    out.push(ColumnSpan { col: span.x + k, y0: sl.y, y1: sl.y + 1, color, alpha });
                }
            }
        }
    }
}

impl RendererAgg {
    /// The combined transform `draw_path` applies to path vertices
    /// (see `agg_point`), for transforming many points.
    pub fn agg_trans(&self, trans: &TransAffine) -> TransAffine {
        Self::path_trans(trans, self.height)
    }

    /// The combined transform `draw_markers` applies to marker points.
    pub fn marker_trans(&self, trans: &TransAffine) -> TransAffine {
        Self::marker_points_trans(trans, self.height)
    }

    /// Record the path of *op* exactly as `draw_artists` records it and
    /// return its column spans in buffer coordinates.  The image is not
    /// modified.
    pub fn record_path_op_spans(&self, op: &ArtistOp<'_>) -> Vec<ColumnSpan> {
        let mut worker = PathWorker::new();
        let mut recorded = RecordedArtist::default();
        // (only the path is wanted; markers are handled by the caller)
        let path_only = ArtistOp { path: op.path.as_ref().map(|p| PathOp { ..*p }), markers: None };
        recorded.record(&mut worker, &path_only, self.width, self.height, self.dpi);
        let mut out = Vec::new();
        spans_from_recorded_path(&recorded.path, &mut out);
        merge_column_spans(&mut out);
        out
    }

    /// Record a path whose vertices are already in Agg buffer coordinates
    /// after the snapper (the caller snapped them and checked the clipper
    /// and simplifier would not change them), at a canonical offset, and
    /// return its column spans relative to the given vertices.  Recording
    /// once per distinct relative geometry and replaying the spans at
    /// whole-pixel offsets gives the same pixels as recording each artist
    /// where it stands: the rasterizer works in 1/256-pixel fixed point.
    pub fn record_snapped_spans(
        &self,
        gc: &Gc,
        face: Option<Rgba>,
        snapped: &[[f64; 2]],
        codes: Option<&[u8]>,
    ) -> Vec<ColumnSpan> {
        const OFFSET: f64 = 4096.0;
        let verts: Vec<[f64; 2]> = snapped.iter().map(|p| [p[0] + OFFSET, p[1] + OFFSET]).collect();
        let mut worker = PathWorker::new();
        worker.ras.reset_clipping();
        worker.ras.clip_box(-1.0e6, -1.0e6, 1.0e6, 1.0e6);
        let face = match face {
            Some(f) if f.a != 0.0 => Face::Some(f.to_rgba8()),
            _ => Face::None,
        };
        let mut curve = ConvCurve::new(SlicePath::new(&verts, codes));
        let mut recorded = RecordedPath::default();
        worker.record(&mut curve, face, gc, self.dpi, &mut recorded);
        let mut out = Vec::new();
        spans_from_recorded_path(&recorded, &mut out);
        for s in &mut out {
            s.col -= OFFSET as i32;
            s.y0 -= OFFSET as i32;
            s.y1 -= OFFSET as i32;
        }
        merge_column_spans(&mut out);
        out
    }

    /// The column spans of a marker stamp relative to the position it is
    /// stamped at (fill, then stroke, as `MarkerStamp::render` blends).
    pub fn marker_template_spans(&self, stamp: &MarkerStamp) -> Vec<ColumnSpan> {
        let mut out = Vec::new();
        if let Some((fb, fc)) = &stamp.fill {
            spans_from_storage(*fc, fb, &mut out);
        }
        spans_from_storage(stamp.edge, &stamp.stroke, &mut out);
        merge_column_spans(&mut out);
        out
    }

    /// Whether `draw_markers` stamps a marker at buffer position (dx, dy)
    /// at all (its culling test).
    pub fn marker_hit(&self, stamp: &MarkerStamp, dx: i32, dy: i32) -> bool {
        stamp.clipping_rect.hit_test(dx as f64, dy as f64)
    }

    /// Apply *spans* (in draw order, clipped to the image) to the image:
    /// every pixel receives its spans' blends in order, simulated per
    /// interval of constant sequence (see the module documentation).
    pub fn apply_column_spans(&mut self, spans: &[ColumnSpan], threads: usize) {
        if spans.is_empty() {
            return;
        }
        let (w, h) = (self.width as usize, self.height as i32);
        // Counting-sort the spans by column (stable, so each column keeps
        // draw order) into one arena; emission appends to a single vector
        // instead of pushing into thousands of per-column vectors.  The
        // sort is parallel over chunks of spans: each chunk's spans of a
        // column land in their own segment of the arena, in chunk order.
        let nchunks = if spans.len() < 65536 { 1 } else { threads.max(1) };
        let chunk_len = spans.len().div_ceil(nchunks);
        let mut counts = vec![0u32; nchunks * (w + 1)];
        {
            let counts_ptr = counts.as_mut_ptr() as usize;
            crate::pool::run(nchunks, |c| {
                // clamped: rounding chunk_len up can leave trailing
                // chunks starting past the end (see batch.rs)
                let lo = (c * chunk_len).min(spans.len());
                let hi = ((c + 1) * chunk_len).min(spans.len());
                // SAFETY: chunk c writes only its own row of counts.
                let row = unsafe { std::slice::from_raw_parts_mut((counts_ptr as *mut u32).add(c * (w + 1)), w + 1) };
                for s in &spans[lo..hi] {
                    row[s.col as usize + 1] += 1;
                }
            });
        }
        // offsets[col]: arena start of the column; cursor[c][col]: where
        // chunk c's spans of the column go.
        let mut offsets = vec![0u32; w + 1];
        let mut cursor = vec![0u32; nchunks * w];
        let mut running = 0u32;
        for col in 0..w {
            offsets[col] = running;
            for c in 0..nchunks {
                cursor[c * w + col] = running;
                running += counts[c * (w + 1) + col + 1];
            }
        }
        offsets[w] = running;
        // Every arena slot is overwritten by the scatter below (the
        // counts sum to spans.len()); it is still zero-initialized
        // first, as `Vec::set_len` on uninitialized elements is UB
        // however plain the element type.  The memset is over memory
        // the scatter is about to write anyway.
        let mut arena: Vec<ColumnSpan> = vec![ColumnSpan::default(); spans.len()];
        {
            let arena_ptr = arena.as_mut_ptr() as usize;
            let cursor_ptr = cursor.as_mut_ptr() as usize;
            crate::pool::run(nchunks, |c| {
                // clamped: rounding chunk_len up can leave trailing
                // chunks starting past the end (see batch.rs)
                let lo = (c * chunk_len).min(spans.len());
                let hi = ((c + 1) * chunk_len).min(spans.len());
                // SAFETY: chunk c writes only its own arena segments
                // (see cursor construction) and its own cursor row.
                let cur = unsafe { std::slice::from_raw_parts_mut((cursor_ptr as *mut u32).add(c * w), w) };
                for s in &spans[lo..hi] {
                    let k = &mut cur[s.col as usize];
                    unsafe { *(arena_ptr as *mut ColumnSpan).add(*k as usize) = *s };
                    *k += 1;
                }
            });
        }
        let columns: Vec<&[ColumnSpan]> = (0..w)
            .map(|c| &arena[offsets[c] as usize..offsets[c + 1] as usize])
            .collect();
        // Sweep in tiles of columns through a scratch tile: writing one
        // column of the image directly strides across the whole buffer
        // and thrashes the cache, while a tile is copied in and out row
        // by row.  Tiles are disjoint sets of pixels, so threads sweeping
        // different tiles write disjoint bytes of the buffer.
        const TILE: usize = 64;
        struct BufPtr(*mut u8);
        unsafe impl Send for BufPtr {}
        unsafe impl Sync for BufPtr {}
        let buf = BufPtr(self.canvas.px().buf.as_mut_ptr());
        let buf = &buf;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = |_: usize| {
            let mut scratch = ColumnScratch::default();
            let mut tile: Vec<u8> = Vec::new();
            loop {
                let c0 = next.fetch_add(TILE, std::sync::atomic::Ordering::Relaxed);
                if c0 >= columns.len() {
                    break;
                }
                let c1 = (c0 + TILE).min(columns.len());
                // The rows this tile's spans touch.
                let (mut ty0, mut ty1) = (h, 0i32);
                for spans in &columns[c0..c1] {
                    for s in *spans {
                        ty0 = ty0.min(s.y0);
                        ty1 = ty1.max(s.y1);
                    }
                }
                if ty1 <= ty0 {
                    continue;
                }
                let tw = c1 - c0;
                let th = (ty1 - ty0) as usize;
                tile.resize(tw * th * 4, 0);
                // SAFETY: tiles are disjoint (see above), the buffer
                // outlives the pool region, and the tile is this
                // thread's own.  The tile's row 0 is image row ty0;
                // sweep_column is given spans shifted by -ty0 through
                // its row offset parameter.
                unsafe {
                    for y in 0..th {
                        let src = std::slice::from_raw_parts(buf.0.add(((ty0 as usize + y) * w + c0) * 4), tw * 4);
                        tile[y * tw * 4..(y + 1) * tw * 4].copy_from_slice(src);
                    }
                    for col in c0..c1 {
                        let spans = columns[col];
                        if !spans.is_empty() {
                            sweep_column(tile.as_mut_ptr(), tw, ty0, ty1, (col - c0) as i32, spans, &mut scratch);
                        }
                    }
                    for y in 0..th {
                        let dst = std::slice::from_raw_parts_mut(buf.0.add(((ty0 as usize + y) * w + c0) * 4), tw * 4);
                        dst.copy_from_slice(&tile[y * tw * 4..(y + 1) * tw * 4]);
                    }
                }
            }
        };
        let threads = if spans.len() < 8192 { 1 } else { threads.max(1) };
        crate::pool::run(threads, work);
    }
}

/// Scratch buffers of `sweep_column`, reused between columns.
#[derive(Default)]
struct ColumnScratch {
    /// (y, span index, is_start) sorted by y
    events: Vec<(i32, u32, bool)>,
    sorted: Vec<(i32, u32, bool)>,
    counts: Vec<u32>,
    /// span indices currently covering the sweep row, in draw order
    active: Vec<u32>,
    cache: Vec<([u8; 4], [u8; 4])>,
    /// opaque-destination blend constants by alpha, then colour
    consts: Vec<Vec<(u32, (u32, u32, u32, u32, u64))>>,
}


/// Blend one column's spans over the tile column, in draw order: the
/// sequential blends, but with the per-artist rasterization already done
/// (the spans are the recorded scanlines) and opaque-destination blend
/// constants cached per colour and alpha.  For ordinary overlap this
/// beats simulating each interval's sequence (whose overhead per interval
/// exceeds the blends it saves); for extreme overlap -- tall spans many
/// deep -- the interval simulation wins and is used instead.
unsafe fn sweep_column(
    buf: *mut u8,
    width: usize,
    row0: i32,
    row1: i32,
    col: i32,
    spans: &[ColumnSpan],
    sc: &mut ColumnScratch,
) {
    let touch: i64 = spans.iter().map(|s| (s.y1 - s.y0) as i64).sum();
    if touch > spans.len() as i64 * 40 {
        // SAFETY: same contract as this function.
        unsafe { sweep_column_intervals(buf, width, row0, row1, col, spans, sc) }
        return;
    }
    if sc.consts.is_empty() {
        sc.consts.resize_with(256, Vec::new);
    }
    let stride = width * 4;
    for s in spans {
        let y0 = s.y0.max(row0);
        let y1 = s.y1.min(row1);
        if y1 <= y0 {
            continue;
        }
        // SAFETY: (col, y0..y1) is inside the tile; see apply_column_spans.
        let mut ptr = unsafe { buf.add(((y0 - row0) as usize * width + col as usize) * 4) };
        if s.alpha == 255 && s.color.a == 255 {
            let pat = [s.color.r, s.color.g, s.color.b, 255];
            for _ in y0..y1 {
                unsafe { std::ptr::copy_nonoverlapping(pat.as_ptr(), ptr, 4) };
                ptr = unsafe { ptr.add(stride) };
            }
            continue;
        }
        let key = u32::from_le_bytes([s.color.r, s.color.g, s.color.b, 0]);
        let slot = &mut sc.consts[s.alpha as usize];
        let (nr, ng, nb, k, m) = match slot.iter().find(|(c, _)| *c == key) {
            Some((_, v)) => *v,
            None => {
                let v = opaque_blend_constants(&s.color, s.alpha);
                slot.push((key, v));
                v
            }
        };
        let mut rc = Recip::new();
        for _ in y0..y1 {
            // SAFETY: see above.
            let px = unsafe { std::slice::from_raw_parts_mut(ptr, 4) };
            if px[3] == 255 {
                px[0] = quotient(nr + px[0] as u32 * k, m);
                px[1] = quotient(ng + px[1] as u32 * k, m);
                px[2] = quotient(nb + px[2] as u32 * k, m);
            } else {
                blend_pix_plain(px, s.color.r, s.color.g, s.color.b, s.alpha, &mut rc);
            }
            ptr = unsafe { ptr.add(stride) };
        }
    }
}

/// Sweep one column: *spans* in draw order, clipped to rows
/// *row0*..*row1* of the image.  Writes the column's pixels in the tile
/// at *buf* (row stride *width* pixels, tile row 0 = image row *row0*).
unsafe fn sweep_column_intervals(
    buf: *mut u8,
    width: usize,
    row0: i32,
    row1: i32,
    col: i32,
    spans: &[ColumnSpan],
    sc: &mut ColumnScratch,
) {
    let height = row1;
    // Events at span ends, counting-sorted by row.
    sc.events.clear();
    sc.events.reserve(spans.len() * 2);
    for (i, s) in spans.iter().enumerate() {
        if s.y1 > s.y0 {
            sc.events.push((s.y0, i as u32, true));
            sc.events.push((s.y1, i as u32, false));
        }
    }
    if sc.events.is_empty() {
        return;
    }
    let rows = height.max(0) as usize;
    sc.counts.clear();
    sc.counts.resize(rows + 2, 0);
    for &(y, _, _) in &sc.events {
        sc.counts[y.clamp(0, height) as usize + 1] += 1;
    }
    for i in 1..sc.counts.len() {
        sc.counts[i] += sc.counts[i - 1];
    }
    sc.sorted.clear();
    sc.sorted.resize(sc.events.len(), (0, 0, false));
    for &e in &sc.events {
        let k = &mut sc.counts[e.0.clamp(0, height) as usize];
        sc.sorted[*k as usize] = e;
        *k += 1;
    }
    std::mem::swap(&mut sc.events, &mut sc.sorted);

    sc.active.clear();
    let mut i = 0usize;
    while i < sc.events.len() {
        let y = sc.events[i].0;
        // Apply every event at y before the interval starting at y:
        // spans starting at y cover it, spans ending at y do not.
        while i < sc.events.len() && sc.events[i].0 == y {
            let (_, idx, start) = sc.events[i];
            match sc.active.binary_search(&idx) {
                Ok(pos) if !start => {
                    sc.active.remove(pos);
                }
                Err(pos) if start => sc.active.insert(pos, idx),
                _ => {}
            }
            i += 1;
        }
        let next_y = if i < sc.events.len() { sc.events[i].0 } else { y };
        let (y0, y1) = (y.max(row0), next_y.min(row1));
        if y1 <= y0 || sc.active.is_empty() {
            continue;
        }
        // A fully opaque blend in the sequence makes the result
        // independent of the initial pixel: simulate only its suffix.
        let saturated = sc
            .active
            .iter()
            .rposition(|&idx| spans[idx as usize].alpha == 255 && spans[idx as usize].color.a == 255);
        sc.cache.clear();
        // A saturated interval's result is the same for every row.
        let saturated_px = saturated.map(|pos| {
            simulate_active(spans, &sc.active[pos + 1..], {
                let c = spans[sc.active[pos] as usize].color;
                [c.r, c.g, c.b, 255]
            }, &mut sc.consts)
        });
        for row in y0..y1 {
            let o = ((row - row0) as usize * width + col as usize) * 4;
            // SAFETY: (col, row) is inside the tile; see apply_column_spans.
            let px = unsafe { std::slice::from_raw_parts_mut(buf.add(o), 4) };
            let out = match saturated_px {
                Some(v) => v,
                None => {
                    let init: [u8; 4] = px.try_into().unwrap();
                    match sc.cache.iter().find(|(k, _)| *k == init) {
                        Some((_, v)) => *v,
                        None => {
                            let v = simulate_active(spans, &sc.active, init, &mut sc.consts);
                            sc.cache.push((init, v));
                            v
                        }
                    }
                }
            };
            px.copy_from_slice(&out);
        }
    }
}


/// Simulate the blends of the active spans (in draw order) over one pixel,
/// exactly as the sequential blends would.  An opaque pixel stays opaque,
/// so its blends use cached opaque-destination constants (the same
/// arithmetic as `blend_pix_plain`, tabulated per colour and alpha).
fn simulate_active(
    spans: &[ColumnSpan],
    active: &[u32],
    mut px: [u8; 4],
    consts: &mut Vec<Vec<(u32, (u32, u32, u32, u32, u64))>>,
) -> [u8; 4] {
    if px[3] != 255 {
        let mut rc = Recip::new();
        for &idx in active {
            let s = &spans[idx as usize];
            if s.alpha == 255 && s.color.a == 255 {
                px = [s.color.r, s.color.g, s.color.b, 255];
            } else {
                blend_pix_plain(&mut px, s.color.r, s.color.g, s.color.b, s.alpha, &mut rc);
            }
        }
        return px;
    }
    if consts.is_empty() {
        consts.resize_with(256, Vec::new);
    }
    for &idx in active {
        let s = &spans[idx as usize];
        if s.alpha == 255 && s.color.a == 255 {
            px = [s.color.r, s.color.g, s.color.b, 255];
            continue;
        }
        let key = u32::from_le_bytes([s.color.r, s.color.g, s.color.b, 0]);
        let slot = &mut consts[s.alpha as usize];
        let (nr, ng, nb, k, m) = match slot.iter().find(|(c, _)| *c == key) {
            Some((_, v)) => *v,
            None => {
                let v = opaque_blend_constants(&s.color, s.alpha);
                slot.push((key, v));
                v
            }
        };
        px[0] = quotient(nr + px[0] as u32 * k, m);
        px[1] = quotient(ng + px[1] as u32 * k, m);
        px[2] = quotient(nb + px[2] as u32 * k, m);
    }
    px
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_spans_match_sequential_blends() {
        // Random spans in few columns over varied initial pixels.
        let mut state = 0x12345678u64;
        let mut rnd = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let colors = [
            Rgba8::new(31, 119, 180, 255),
            Rgba8::new(0, 0, 0, 255),
            Rgba8::new(255, 127, 14, 200),
            Rgba8::new(200, 30, 30, 90),
        ];
        for _ in 0..50 {
            let (w, h) = (9usize, 40i32);
            let mut seq_spans: Vec<ColumnSpan> = Vec::new();
            for _ in 0..300 {
                let col = (rnd() % w as u32) as i32;
                let y0 = (rnd() % 44) as i32 - 2;
                let y1 = y0 + (rnd() % 12) as i32;
                let s = ColumnSpan {
                    col,
                    y0: y0.max(0),
                    y1: y1.min(h),
                    color: colors[(rnd() % 4) as usize],
                    alpha: (rnd() % 256) as u8,
                };
                if s.alpha != 0 && s.y1 > s.y0 {
                    seq_spans.push(s);
                }
            }
            let mut a = RendererAgg::new(w as u32, h as u32, 100.0);
            let mut b = RendererAgg::new(w as u32, h as u32, 100.0);
            for r in [&mut a, &mut b] {
                for (i, px) in r.px().buf.chunks_exact_mut(4).enumerate() {
                    px.copy_from_slice(&[(i * 37 % 256) as u8, (i * 91 % 256) as u8, 200, [255, 0, 77][i % 3]]);
                }
            }
            // Sequential: blend each span pixel by pixel in draw order.
            for s in &seq_spans {
                for y in s.y0..s.y1 {
                    let o = (y as usize * w + s.col as usize) * 4;
                    let px = &mut a.px().buf[o..o + 4];
                    if s.alpha == 255 && s.color.a == 255 {
                        px.copy_from_slice(&[s.color.r, s.color.g, s.color.b, 255]);
                    } else {
                        blend_pix_plain(px, s.color.r, s.color.g, s.color.b, s.alpha, &mut Recip::new());
                    }
                }
            }
            b.apply_column_spans(&seq_spans, 4);
            assert_eq!(a.buffer(), b.buffer());
        }
    }
}
