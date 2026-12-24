//! Pixel formats: RGBA32 with matplotlib's `fixed_blender_rgba_plain`,
//! an 8-bit alpha mask (`amask_no_clip_gray8`), and `pixfmt_amask_adaptor`.

use super::basics::uround;

/// Floating point colour (`agg::rgba`).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rgba {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl Rgba {
    pub const fn new(r: f64, g: f64, b: f64, a: f64) -> Self {
        Rgba { r, g, b, a }
    }
    pub fn to_rgba8(&self) -> Rgba8 {
        Rgba8 {
            r: uround(self.r * 255.0) as u8,
            g: uround(self.g * 255.0) as u8,
            b: uround(self.b * 255.0) as u8,
            a: uround(self.a * 255.0) as u8,
        }
    }
}

/// 8-bit RGBA colour (`agg::rgba8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba8 {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Rgba8 { r, g, b, a }
    }
    #[inline(always)]
    pub fn is_transparent(&self) -> bool {
        self.a == 0
    }
    #[inline(always)]
    pub fn is_opaque(&self) -> bool {
        self.a == 255
    }
}

/// `rgba8::multiply` / `mult_cover`.
#[inline(always)]
pub fn mult_cover(a: u8, b: u8) -> u8 {
    let t = a as u32 * b as u32 + 128;
    (((t >> 8) + t) >> 8) as u8
}

/// `gray8::lerp` / `rgba8::lerp`.
#[inline(always)]
pub fn lerp(p: u8, q: u8, a: u8) -> u8 {
    let t: i32 = (q as i32 - p as i32) * a as i32 + 128 - (p > q) as i32;
    (p as i32 + (((t >> 8) + t) >> 8)) as u8
}

/// matplotlib's `fixed_blender_rgba_plain::blend_pix` (without cover), with
/// Agg's integer divisions (kept for reference and tests).
#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
fn blend_pix_plain_div(p: &mut [u8], cr: u8, cg: u8, cb: u8, alpha: u8) {
    if alpha == 0 {
        return;
    }
    // calc_type is unsigned 32-bit in Agg; intermediate results always fit
    // into the non-negative i64 range so plain i64 arithmetic is identical.
    let a0 = p[3] as i64;
    let r = p[0] as i64 * a0;
    let g = p[1] as i64 * a0;
    let b = p[2] as i64 * a0;
    let alpha = alpha as i64;
    let a = ((alpha + a0) << 8) - alpha * a0;
    p[3] = (a >> 8) as u8;
    p[0] = ((((cr as i64) << 8) - r) * alpha + (r << 8)).wrapping_div(a) as u8;
    p[1] = ((((cg as i64) << 8) - g) * alpha + (g << 8)).wrapping_div(a) as u8;
    p[2] = ((((cb as i64) << 8) - b) * alpha + (b << 8)).wrapping_div(a) as u8;
}

/// The division of `blend_pix_plain` for the last (alpha, destination
/// alpha) pair: within a span the pair rarely changes (an opaque destination
/// keeps it constant), so most pixels need no division.
///
/// The numerators are below 2^26 and the divisors d at most 2^16, so with
/// m = ceil(2^42 / d), floor(n / d) == (n * m) >> 42 exactly (Granlund &
/// Montgomery: m * d - 2^42 < d <= 2^16).
#[derive(Clone, Copy)]
pub struct Recip {
    key: u32,
    m: u64,
}

impl Recip {
    #[inline(always)]
    pub const fn new() -> Self {
        Recip { key: u32::MAX, m: 0 }
    }
}

#[inline(always)]
fn magic(d: u32) -> u64 {
    ((1u64 << 42) + d as u64 - 1) / d as u64
}

#[inline(always)]
pub(crate) fn quotient(n: u32, m: u64) -> u8 {
    ((n as u64 * m) >> 42) as u8
}

/// matplotlib's `fixed_blender_rgba_plain::blend_pix` (without cover):
/// identical results to `blend_pix_plain_div`.
#[inline(always)]
pub(crate) fn blend_pix_plain(p: &mut [u8], cr: u8, cg: u8, cb: u8, alpha: u8, rc: &mut Recip) {
    if alpha == 0 {
        return;
    }
    let a0 = p[3] as u32;
    let alpha = alpha as u32;
    let a = ((alpha + a0) << 8) - alpha * a0;
    let key = (alpha << 8) | a0;
    if key != rc.key {
        rc.key = key;
        rc.m = magic(a);
    }
    let r = rc.m;
    // ((c << 8) - x) * alpha + (x << 8) with x = channel * a0, rearranged
    // into its two non-negative terms
    let inv = 256 - alpha;
    let ca = alpha << 8;
    p[3] = (a >> 8) as u8;
    p[0] = quotient(cr as u32 * ca + p[0] as u32 * a0 * inv, r);
    p[1] = quotient(cg as u32 * ca + p[1] as u32 * a0 * inv, r);
    p[2] = quotient(cb as u32 * ca + p[2] as u32 * a0 * inv, r);
}

/// `blend_pix_plain` of one colour and alpha over a row: pixels with an
/// opaque destination (the usual case) use constants computed once.
#[inline(always)]
fn blend_row_plain(row: &mut [u8], c: &Rgba8, alpha: u8) {
    if alpha == 0 {
        return;
    }
    let (nr, ng, nb, k, m) = opaque_blend_constants(c, alpha);
    let q = |n: u32| quotient(n, m);
    let mut rc = Recip::new();
    for p in row.chunks_exact_mut(4) {
        if p[3] == 255 {
            p[0] = q(nr + p[0] as u32 * k);
            p[1] = q(ng + p[1] as u32 * k);
            p[2] = q(nb + p[2] as u32 * k);
            // (((alpha + 255) << 8) - alpha * 255) >> 8
            p[3] = 255;
        } else {
            blend_pix_plain(p, c.r, c.g, c.b, alpha, &mut rc);
        }
    }
}

/// `blend_row_plain` with the opaque-destination results of `luts`.
#[inline(always)]
fn blend_row_plain_lut(row: &mut [u8], c: &Rgba8, alpha: u8, luts: &mut BlendLuts) {
    if alpha == 0 {
        return;
    }
    let t = luts.get(c, alpha);
    let mut rc = Recip::new();
    for p in row.chunks_exact_mut(4) {
        if p[3] == 255 {
            p[0] = t[0][p[0] as usize];
            p[1] = t[1][p[1] as usize];
            p[2] = t[2][p[2] as usize];
        } else {
            blend_pix_plain(p, c.r, c.g, c.b, alpha, &mut rc);
        }
    }
}

/// For a0 == 255 the divisor d = 65280 + alpha of `blend_pix_plain` is
/// constant; the numerators are below 2^26, so (Granlund & Montgomery)
/// floor(n / d) == (n * ceil(2^42 / d)) >> 42 exactly.  Returns the colour
/// terms of the numerators, the factor of the old channel value and the
/// multiplier.
#[inline(always)]
pub(crate) fn opaque_blend_constants(c: &Rgba8, alpha: u8) -> (u32, u32, u32, u32, u64) {
    let al = alpha as u32;
    let a = ((al + 255) << 8) - al * 255;
    let ca = al << 8;
    (c.r as u32 * ca, c.g as u32 * ca, c.b as u32 * ca, 255 * (256 - al), magic(a))
}

#[inline(always)]
fn blend_pix_cover(p: &mut [u8], c: &Rgba8, cover: u8, rc: &mut Recip) {
    blend_pix_plain(p, c.r, c.g, c.b, mult_cover(c.a, cover), rc);
}

#[inline(always)]
fn blend_pix(p: &mut [u8], c: &Rgba8, rc: &mut Recip) {
    blend_pix_plain(p, c.r, c.g, c.b, c.a, rc);
}

#[inline(always)]
fn set_pix(p: &mut [u8], c: &Rgba8) {
    p[0] = c.r;
    p[1] = c.g;
    p[2] = c.b;
    p[3] = c.a;
}

#[inline(always)]
fn copy_or_blend_pix_cover(p: &mut [u8], c: &Rgba8, cover: u8, rc: &mut Recip) {
    if !c.is_transparent() {
        if c.is_opaque() && cover == 255 {
            set_pix(p, c);
        } else {
            blend_pix_cover(p, c, cover, rc);
        }
    }
}

#[inline(always)]
fn copy_or_blend_pix(p: &mut [u8], c: &Rgba8, rc: &mut Recip) {
    if !c.is_transparent() {
        if c.is_opaque() {
            set_pix(p, c);
        } else {
            blend_pix(p, c, rc);
        }
    }
}

/// Repeated application of a single coverage to an opaque pixel buffer.
/// For an opaque ink and destination, the fixed blender produces
/// p + floor((c - p) * 256 * a / (65280 + a)). Look for an exact
/// fixed-point multiplier for all possible 8-bit differences. One of
/// the two nearest coefficients works for every coverage (tested below).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OpaqueCover {
    scale: u16,
}

impl OpaqueCover {
    pub(crate) fn new(alpha: u8) -> Self {
        static TABLE: std::sync::OnceLock<[OpaqueCover; 256]> = std::sync::OnceLock::new();
        TABLE.get_or_init(|| std::array::from_fn(|a| Self::prepare(a as u8)))[alpha as usize]
    }

    fn prepare(alpha: u8) -> Self {
        let num = i64::from(alpha) * 256;
        let den = 65280 + i64::from(alpha);
        let floor = (num << 16) / den;
        let scale = [floor, floor + 1]
            .into_iter()
            .find(|&k| (-255i64..=255).all(|d| (d * k) >> 16 == (d * num).div_euclid(den)))
            .expect("exact 16-bit coverage multiplier") as u16;
        Self { scale }
    }

    #[inline(always)]
    pub(crate) fn solid(self) -> bool {
        self.scale == 255 << 8
    }

    /// Two identical antialiased edges and an opaque center. The first
    /// and last columns use the same multiplier. Process all three in
    /// one pass so small spans do not need three vector loops.
    #[inline(always)]
    pub(crate) fn stripe(self, pixels: &mut [[u8; 4]], stride: usize, c: &Rgba8) {
        assert!(stride <= pixels.len() / 2);
        let len = pixels.len() - stride * 2;
        assert!(len <= stride);
        let ink = [c.r, c.g, c.b, 255];
        #[cfg(target_arch = "x86_64")]
        if len >= 8 && !self.solid() && std::is_x86_feature_detected!("avx2") {
            // SAFETY: all three spans are non-overlapping, at least
            // eight pixels long, and the CPU supports AVX2.
            return unsafe { self.stripe_avx2(pixels, stride, ink) };
        }
        let (left, others) = pixels.split_at_mut(stride);
        let (center, right) = others.split_at_mut(stride);
        center[..len].fill(ink);
        self.blend(left[..len].as_flattened_mut(), c);
        self.blend(right.as_flattened_mut(), c);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn stripe_avx2(self, pixels: &mut [[u8; 4]], stride: usize, ink: [u8; 4]) {
        use std::arch::x86_64::*;
        let z = _mm256_setzero_si256();
        let color = _mm256_set1_epi32(i32::from_le_bytes(ink));
        let src = _mm256_unpacklo_epi8(color, z);
        let mul = _mm256_set1_epi16(self.scale as i16);
        let half = |old| {
            let delta = _mm256_mulhi_epi16(_mm256_sub_epi16(src, old), mul);
            _mm256_add_epi16(if self.scale > 32767 { src } else { old }, delta)
        };
        let eight = |v| _mm256_packus_epi16(half(_mm256_unpacklo_epi8(v, z)), half(_mm256_unpackhi_epi8(v, z)));
        let end = pixels.len() - 2 * stride - 8;
        // SAFETY: each load and store accesses exactly eight complete
        // pixels. Offsets are <= end within each of the three spans.
        // The final vector can overlap the previous one, so read its
        // inputs before starting the loop. Unaligned loads are required.
        let p = pixels.as_mut_ptr();
        let load = |i| eight(_mm256_loadu_si256(p.add(i).cast()));
        let store = |i, l, r| {
            _mm256_storeu_si256(p.add(i).cast(), l);
            _mm256_storeu_si256(p.add(stride + i).cast(), color);
            _mm256_storeu_si256(p.add(2 * stride + i).cast(), r);
        };
        let last = (load(end), load(end + 2 * stride));
        for i in (0..end).step_by(8) {
            store(i, load(i), load(i + 2 * stride));
        }
        store(end, last.0, last.1);
    }

    /// Only for an opaque ink on a known opaque row of whole RGBA pixels.
    #[inline(always)]
    pub(crate) fn blend(self, row: &mut [u8], c: &Rgba8) {
        if self.scale == 0 {
            return;
        }
        let ink = [c.r, c.g, c.b, 255];
        let pixels = row.as_chunks_mut::<4>().0;
        if self.solid() {
            pixels.fill(ink);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: x86-64 includes SSE2. blend_sse2 only accesses
            // whole pixels and is passed a checked slice, including tails.
            unsafe { self.blend_sse2(pixels, ink) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let scale = self.scale as i16 as i32;
            for p in pixels {
                for k in 0..4 {
                    let d = i32::from(ink[k]) - i32::from(p[k]);
                    let base = if self.scale > 32767 { ink[k] } else { p[k] };
                    p[k] = base.wrapping_add(((d * scale) >> 16) as u8);
                }
            }
        }
    }

    // pmulhw takes the high 16 bits of a signed product. For multipliers
    // larger than 32767 compute ink + (ink-old)*(scale-65536)/65536.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn blend_sse2(self, pixels: &mut [[u8; 4]], ink: [u8; 4]) {
        use std::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let src = _mm_unpacklo_epi8(_mm_set1_epi32(i32::from_le_bytes(ink)), zero);
        let multiplier = _mm_set1_epi16(self.scale as i16);
        let blend = |v| {
            let diff = _mm_mulhi_epi16(_mm_sub_epi16(src, v), multiplier);
            _mm_add_epi16(if self.scale > 32767 { src } else { v }, diff)
        };
        let (blocks, tail) = pixels.as_chunks_mut::<4>();
        for b in blocks {
            let ptr = b.as_mut_ptr().cast();
            // A block consists of exactly 16 bytes. No alignment required.
            let v = _mm_loadu_si128(ptr);
            let lo = blend(_mm_unpacklo_epi8(v, zero));
            let hi = blend(_mm_unpackhi_epi8(v, zero));
            _mm_storeu_si128(ptr, _mm_packus_epi16(lo, hi));
        }
        let (pairs, rest) = tail.as_chunks_mut::<2>();
        for pair in pairs {
            let ptr = pair.as_mut_ptr().cast();
            let v = blend(_mm_unpacklo_epi8(_mm_loadl_epi64(ptr), zero));
            _mm_storel_epi64(ptr, _mm_packus_epi16(v, zero));
        }
        if let Some(p) = rest.first_mut() {
            let v = blend(_mm_unpacklo_epi8(_mm_cvtsi32_si128(i32::from_le_bytes(*p)), zero));
            *p = _mm_cvtsi128_si32(_mm_packus_epi16(v, zero)).to_le_bytes();
        }
    }
}

/// Abstract pixel format used by [`super::renderer::RendererBase`].
pub trait PixFmt {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn copy_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8);
    fn blend_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, cover: u8);
    fn blend_solid_hspan(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, covers: &[u8]);
    fn blend_color_hspan(&mut self, x: i32, y: i32, len: u32, colors: &[Rgba8], covers: Option<&[u8]>, cover: u8);
}

/// Rows at least this long are blended through a `BlendLuts` table.
const LUT_MIN_PIXELS: usize = 64;

/// `blend_row_plain` results over an opaque destination for recent (colour,
/// alpha) pairs: the new value of each channel for each old value (the same
/// arithmetic, tabulated), one slot per alpha.
#[derive(Clone, Default)]
struct BlendLuts {
    slots: Vec<Option<(u32, Option<Box<[[u8; 256]; 3]>>, u32)>>,
}

impl BlendLuts {
    fn build(c: &Rgba8, alpha: u8) -> Box<[[u8; 256]; 3]> {
        let (nr, ng, nb, k, m) = opaque_blend_constants(c, alpha);
        let mut t = Box::new([[0u8; 256]; 3]);
        for x in 0..256u32 {
            t[0][x as usize] = quotient(nr + x * k, m);
            t[1][x as usize] = quotient(ng + x * k, m);
            t[2][x as usize] = quotient(nb + x * k, m);
        }
        t
    }

    fn get(&mut self, c: &Rgba8, alpha: u8) -> &[[u8; 256]; 3] {
        if self.slots.is_empty() {
            self.slots.resize_with(256, || None);
        }
        let key = u32::from_le_bytes([c.r, c.g, c.b, 0]);
        let slot = &mut self.slots[alpha as usize];
        if !matches!(slot, Some((k, Some(_), _)) if *k == key) {
            *slot = Some((key, Some(Self::build(c, alpha)), u32::MAX));
        }
        slot.as_ref().unwrap().1.as_ref().unwrap()
    }

    /// The table for (colour, alpha) once that pair has been seen often
    /// enough to be worth tabulating (text glyph covers repeat thousands
    /// of times; a one-off span colour does not).  None until then.
    fn get_counted(&mut self, c: &Rgba8, alpha: u8) -> Option<&[[u8; 256]; 3]> {
        const BUILD_AFTER: u32 = 128;
        if self.slots.is_empty() {
            self.slots.resize_with(256, || None);
        }
        let key = u32::from_le_bytes([c.r, c.g, c.b, 0]);
        let slot = &mut self.slots[alpha as usize];
        let matches = matches!(slot, Some((k, _, _)) if *k == key);
        if !matches {
            *slot = Some((key, None, 1));
            return None;
        }
        let (_, table, count) = slot.as_mut().unwrap();
        if table.is_none() {
            *count += 1;
            if *count >= BUILD_AFTER {
                *table = Some(Self::build(c, alpha));
            }
        }
        table.as_deref()
    }
}

/// RGBA32 image buffer (top row first) with matplotlib's plain blender.
#[derive(Clone)]
pub struct PixfmtRgba32 {
    pub width: u32,
    pub height: u32,
    pub buf: Vec<u8>,
    luts: BlendLuts,
}

impl PixfmtRgba32 {
    pub fn new(width: u32, height: u32) -> Self {
        PixfmtRgba32 { width, height, buf: vec![0; width as usize * height as usize * 4], luts: BlendLuts::default() }
    }

    /// Fill the rectangle (x0, y0)..(x1, y1) with one colour, in parallel
    /// row bands when it is large (a full-canvas figure patch).
    pub fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: &Rgba8) {
        let (w, h) = (self.width as i32, self.height as i32);
        let (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(w), y1.min(h));
        if x1 <= x0 || y1 <= y0 || w == 0 {
            return;
        }
        let pixels = (x1 - x0) as usize * (y1 - y0) as usize;
        let threads = crate::pool::threads();
        if pixels < (1 << 20) || threads <= 1 {
            for y in y0..y1 {
                let o = (y as usize * w as usize + x0 as usize) * 4;
                fill_pattern(&mut self.buf[o..o + (x1 - x0) as usize * 4], c);
            }
            return;
        }
        let stride = w as usize * 4;
        let rows = (y1 - y0) as usize;
        let band = rows.div_ceil(threads * 2).max(1);
        let pat = *c;
        let (fx0, fx1) = (x0 as usize, x1 as usize);
        let chunks: Vec<&mut [u8]> = self.buf[y0 as usize * stride..y1 as usize * stride]
            .chunks_mut(band * stride)
            .collect();
        crate::pool::for_each(threads, chunks, |chunk| {
            for row in chunk.chunks_mut(stride) {
                fill_pattern(&mut row[fx0 * 4..fx1 * 4], &pat);
            }
        });
    }

    #[inline(always)]
    fn offset(&self, x: i32, y: i32) -> usize {
        (y as usize * self.width as usize + x as usize) * 4
    }

    pub fn pixel(&self, x: i32, y: i32) -> Rgba8 {
        let o = self.offset(x, y);
        Rgba8::new(self.buf[o], self.buf[o + 1], self.buf[o + 2], self.buf[o + 3])
    }

    pub fn blend_pixel(&mut self, x: i32, y: i32, c: &Rgba8, cover: u8) {
        let o = self.offset(x, y);
        copy_or_blend_pix_cover(&mut self.buf[o..o + 4], c, cover, &mut Recip::new());
    }
}


/// Fill a row of RGBA pixels with one colour (a pattern fill, as fast as
/// the memory system allows; the per-pixel `set_pix` loop was not
/// vectorized and dominated the cost of large figure/axes patches).
#[inline]
fn fill_pattern(row: &mut [u8], c: &Rgba8) {
    let pat = [c.r, c.g, c.b, c.a];
    let (pre, mid, post) = unsafe { row.align_to_mut::<u32>() };
    // The row starts at a pixel boundary of a 4-byte-aligned buffer in
    // practice; handle any unaligned head/tail bytewise regardless.
    for (i, b) in pre.iter_mut().enumerate() {
        *b = pat[i % 4];
    }
    mid.fill(u32::from_le_bytes(pat));
    let off = pre.len() + mid.len() * 4;
    for (i, b) in post.iter_mut().enumerate() {
        *b = pat[(off + i) % 4];
    }
}

/// The plain RGBA32 blender of a type with `width`, `height`, `buf`, `luts`
/// and `offset(x, y)`.
macro_rules! impl_rgba32_pixfmt {
    ($ty:ty) => {
        impl PixFmt for $ty {
    #[inline(always)]
    fn width(&self) -> u32 {
        self.width
    }
    #[inline(always)]
    fn height(&self) -> u32 {
        self.height
    }

    fn copy_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8) {
        let o = self.offset(x, y);
        fill_pattern(&mut self.buf[o..o + len as usize * 4], c);
    }

    fn blend_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, cover: u8) {
        if c.is_transparent() {
            return;
        }
        let o = self.offset(x, y);
        let row = &mut self.buf[o..o + len as usize * 4];
        if c.is_opaque() && cover == 255 {
            fill_pattern(row, c);
        } else {
            let alpha = if cover == 255 { c.a } else { mult_cover(c.a, cover) };
            if len as usize >= LUT_MIN_PIXELS {
                blend_row_plain_lut(row, c, alpha, &mut self.luts);
            } else {
                blend_row_plain(row, c, alpha);
            }
        }
    }

    fn blend_solid_hspan(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, covers: &[u8]) {
        if c.is_transparent() {
            return;
        }
        let o = self.offset(x, y);
        let (buf, luts) = (&mut self.buf[..], &mut self.luts);
        let row = &mut buf[o..o + len as usize * 4];
        let opaque = c.is_opaque();
        let mut rc = Recip::new();
        for (p, &cv) in row.chunks_exact_mut(4).zip(covers.iter()) {
            if opaque && cv == 255 {
                set_pix(p, c);
            } else if cv != 0 && p != [c.r, c.g, c.b, 255] {
                // Dense, uniform markers frequently cover pixels that are
                // already opaque and exactly the source color (0.1.0 skip);
                // other opaque destinations go through the LUT.
                let alpha = mult_cover(c.a, cv);
                if alpha != 0 {
                    if p[3] == 255 {
                        match luts.get_counted(c, alpha) {
                            Some(t) => {
                                p[0] = t[0][p[0] as usize];
                                p[1] = t[1][p[1] as usize];
                                p[2] = t[2][p[2] as usize];
                            }
                            None => blend_pix_plain(p, c.r, c.g, c.b, alpha, &mut rc),
                        }
                    } else {
                        blend_pix_plain(p, c.r, c.g, c.b, alpha, &mut rc);
                    }
                }
            }
        }
    }

    fn blend_color_hspan(&mut self, x: i32, y: i32, len: u32, colors: &[Rgba8], covers: Option<&[u8]>, cover: u8) {
        let o = self.offset(x, y);
        let row = &mut self.buf[o..o + len as usize * 4];
        let mut rc = Recip::new();
        match covers {
            Some(cvs) => {
                for ((p, c), &cv) in row.chunks_exact_mut(4).zip(colors.iter()).zip(cvs.iter()) {
                    copy_or_blend_pix_cover(p, c, cv, &mut rc);
                }
            }
            None => {
                if cover == 255 {
                    for (p, c) in row.chunks_exact_mut(4).zip(colors.iter()) {
                        copy_or_blend_pix(p, c, &mut rc);
                    }
                } else {
                    for (p, c) in row.chunks_exact_mut(4).zip(colors.iter()) {
                        copy_or_blend_pix_cover(p, c, cover, &mut rc);
                    }
                }
            }
        }
    }
        }
    };
}

impl_rgba32_pixfmt!(PixfmtRgba32);
impl_rgba32_pixfmt!(PixfmtBand<'_>);

/// Some rows of a `PixfmtRgba32` (`PixfmtRgba32::bands`): a renderer whose
/// clip box is within them blends as it would into the whole image.
pub struct PixfmtBand<'a> {
    pub width: u32,
    /// the height of the whole image
    pub height: u32,
    /// the rows `y0..y1` of the image
    pub y0: i32,
    pub y1: i32,
    buf: &'a mut [u8],
    luts: BlendLuts,
}

impl PixfmtBand<'_> {
    #[inline(always)]
    fn offset(&self, x: i32, y: i32) -> usize {
        ((y - self.y0) as usize * self.width as usize + x as usize) * 4
    }
}

impl PixfmtRgba32 {
    /// The image as bands of *rows* rows (the last one of what is left),
    /// which threads can blend into at the same time.
    pub fn bands(&mut self, rows: usize) -> Vec<PixfmtBand<'_>> {
        let (width, height) = (self.width, self.height);
        let rows = rows.max(1);
        self.buf
            .chunks_mut((rows * width as usize * 4).max(1))
            .enumerate()
            .map(|(k, buf)| {
                let y0 = (k * rows) as i32;
                let y1 = y0 + (buf.len() / (width as usize * 4).max(1)) as i32;
                PixfmtBand { width, height, y0, y1, buf, luts: BlendLuts::default() }
            })
            .collect()
    }
}

/// 8-bit alpha mask buffer (`amask_no_clip_gray8` over a gray8 buffer).
#[derive(Clone)]
pub struct AlphaMask {
    pub width: u32,
    pub height: u32,
    pub buf: Vec<u8>,
}

impl AlphaMask {
    pub fn new(width: u32, height: u32) -> Self {
        AlphaMask { width, height, buf: vec![0; width as usize * height as usize] }
    }

    pub fn clear(&mut self) {
        self.buf.iter_mut().for_each(|v| *v = 0);
    }

    #[inline(always)]
    pub fn pixel(&self, x: i32, y: i32) -> u8 {
        self.buf[y as usize * self.width as usize + x as usize]
    }

    #[inline(always)]
    pub fn combine_pixel(&self, x: i32, y: i32, val: u8) -> u8 {
        ((255u32 + val as u32 * self.pixel(x, y) as u32) >> 8) as u8
    }

    #[inline]
    pub fn fill_hspan(&self, x: i32, y: i32, dst: &mut [u8]) {
        let o = y as usize * self.width as usize + x as usize;
        let n = dst.len();
        dst.copy_from_slice(&self.buf[o..o + n]);
    }

    #[inline]
    pub fn combine_hspan(&self, x: i32, y: i32, dst: &mut [u8]) {
        let o = y as usize * self.width as usize + x as usize;
        let n = dst.len();
        for (d, &m) in dst.iter_mut().zip(self.buf[o..o + n].iter()) {
            *d = ((255u32 + *d as u32 * m as u32) >> 8) as u8;
        }
    }
}

/// Gray8 pixel format used to render clip paths into the alpha mask.
pub struct PixfmtGray8<'a> {
    pub mask: &'a mut AlphaMask,
}

impl<'a> PixfmtGray8<'a> {
    #[inline(always)]
    fn blend_gray(p: &mut u8, v: u8, alpha: u8, cover: u8) {
        *p = lerp(*p, v, mult_cover(alpha, cover));
    }
}

impl<'a> PixFmt for PixfmtGray8<'a> {
    fn width(&self) -> u32 {
        self.mask.width
    }
    fn height(&self) -> u32 {
        self.mask.height
    }
    // For gray8 the colour's `r` channel is used as the gray value `v`.
    fn copy_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8) {
        let o = y as usize * self.mask.width as usize + x as usize;
        for p in &mut self.mask.buf[o..o + len as usize] {
            *p = c.r;
        }
    }
    fn blend_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, cover: u8) {
        if c.is_transparent() {
            return;
        }
        let o = y as usize * self.mask.width as usize + x as usize;
        let row = &mut self.mask.buf[o..o + len as usize];
        if c.is_opaque() && cover == 255 {
            for p in row {
                *p = c.r;
            }
        } else {
            for p in row {
                Self::blend_gray(p, c.r, c.a, cover);
            }
        }
    }
    fn blend_solid_hspan(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, covers: &[u8]) {
        if c.is_transparent() {
            return;
        }
        let o = y as usize * self.mask.width as usize + x as usize;
        let row = &mut self.mask.buf[o..o + len as usize];
        for (p, &cv) in row.iter_mut().zip(covers.iter()) {
            if c.is_opaque() && cv == 255 {
                *p = c.r;
            } else {
                Self::blend_gray(p, c.r, c.a, cv);
            }
        }
    }
    fn blend_color_hspan(&mut self, x: i32, y: i32, len: u32, colors: &[Rgba8], covers: Option<&[u8]>, cover: u8) {
        let o = y as usize * self.mask.width as usize + x as usize;
        let row = &mut self.mask.buf[o..o + len as usize];
        for (i, p) in row.iter_mut().enumerate() {
            let c = colors[i];
            let cv = covers.map(|c| c[i]).unwrap_or(cover);
            if !c.is_transparent() {
                if c.is_opaque() && cv == 255 {
                    *p = c.r;
                } else {
                    Self::blend_gray(p, c.r, c.a, cv);
                }
            }
        }
    }
}

/// `agg::pixfmt_amask_adaptor<pixfmt, amask_no_clip_gray8>`.
pub struct PixfmtAmaskAdaptor<'a, P: PixFmt> {
    pub pixf: &'a mut P,
    pub mask: &'a AlphaMask,
    span: Vec<u8>,
}

impl<'a, P: PixFmt> PixfmtAmaskAdaptor<'a, P> {
    pub fn new(pixf: &'a mut P, mask: &'a AlphaMask) -> Self {
        PixfmtAmaskAdaptor { pixf, mask, span: Vec::new() }
    }
}

impl<'a, P: PixFmt> PixFmt for PixfmtAmaskAdaptor<'a, P> {
    fn width(&self) -> u32 {
        self.pixf.width()
    }
    fn height(&self) -> u32 {
        self.pixf.height()
    }
    fn copy_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8) {
        self.span.resize(len as usize, 0);
        self.mask.fill_hspan(x, y, &mut self.span);
        let span = std::mem::take(&mut self.span);
        self.pixf.blend_solid_hspan(x, y, len, c, &span);
        self.span = span;
    }
    fn blend_hline(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, _cover: u8) {
        // Note: Agg ignores `cover` here and starts from a full cover.
        self.span.clear();
        self.span.resize(len as usize, 255);
        self.mask.combine_hspan(x, y, &mut self.span);
        let span = std::mem::take(&mut self.span);
        self.pixf.blend_solid_hspan(x, y, len, c, &span);
        self.span = span;
    }
    fn blend_solid_hspan(&mut self, x: i32, y: i32, len: u32, c: &Rgba8, covers: &[u8]) {
        self.span.clear();
        self.span.extend_from_slice(&covers[..len as usize]);
        self.mask.combine_hspan(x, y, &mut self.span);
        let span = std::mem::take(&mut self.span);
        self.pixf.blend_solid_hspan(x, y, len, c, &span);
        self.span = span;
    }
    fn blend_color_hspan(&mut self, x: i32, y: i32, len: u32, colors: &[Rgba8], covers: Option<&[u8]>, cover: u8) {
        self.span.clear();
        match covers {
            Some(cvs) => {
                self.span.extend_from_slice(&cvs[..len as usize]);
                self.mask.combine_hspan(x, y, &mut self.span);
            }
            None => {
                self.span.resize(len as usize, 0);
                self.mask.fill_hspan(x, y, &mut self.span);
            }
        }
        let span = std::mem::take(&mut self.span);
        self.pixf.blend_color_hspan(x, y, len, colors, Some(&span), cover);
        self.span = span;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The division-free blend equals Agg's for every colour channel,
    /// destination channel, alpha and destination alpha (2^32 cases; run
    /// with `cargo test --release -- --ignored`).
    #[test]
    #[ignore]
    fn plain_blend_exhaustive() {
        for alpha in 1..=255u8 {
            let mut rc = Recip::new();
            for a0 in 0..=255u8 {
                for c in 0..=255u8 {
                    for x in 0..=255u8 {
                        let mut p = [x, x, x, a0];
                        let mut q = p;
                        blend_pix_plain_div(&mut p, c, c, c, alpha);
                        blend_pix_plain(&mut q, c, c, c, alpha, &mut rc);
                        assert_eq!(p, q, "alpha {alpha} a0 {a0} c {c} x {x}");
                    }
                }
            }
        }
    }

    #[test]
    fn row_blend_opaque_exhaustive() {
        for alpha in 0..=255u8 {
            for c in 0..=255u8 {
                let mut row: Vec<u8> = (0..=255u8).flat_map(|x| [x, x, 255 - x, 255]).collect();
                let mut expect = row.clone();
                for p in expect.chunks_exact_mut(4) {
                    blend_pix_plain_div(p, c, 255 - c, c, alpha);
                }
                blend_row_plain(&mut row, &Rgba8::new(c, 255 - c, c, 255), alpha);
                assert_eq!(row, expect, "alpha {alpha} c {c}");
            }
        }
    }

    #[test]
    fn row_blend_lut_sampled() {
        let mut s = 4242u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        let mut luts = BlendLuts::default();
        for _ in 0..20000 {
            let n = (next() % 300) as usize + 1;
            let mut row: Vec<u8> = (0..4 * n).map(|_| next() as u8).collect();
            for p in row.chunks_exact_mut(4) {
                if next() % 4 != 0 {
                    p[3] = 255;
                }
            }
            // few colours and alphas, so that the cached tables are reused
            let [r, g, b, _] = (next() % 3 * 0x203040).to_le_bytes();
            let c = Rgba8::new(r, g, b, 255);
            let alpha = (next() % 6 * 51) as u8;
            let mut expect = row.clone();
            for p in expect.chunks_exact_mut(4) {
                blend_pix_plain_div(p, c.r, c.g, c.b, alpha);
            }
            blend_row_plain_lut(&mut row, &c, alpha, &mut luts);
            assert_eq!(row, expect);
        }
    }

    #[test]
    fn row_blend_sampled() {
        let mut s = 987654321u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        for _ in 0..20000 {
            let n = (next() % 64) as usize + 1;
            let mut row: Vec<u8> = (0..4 * n).map(|_| next() as u8).collect();
            for p in row.chunks_exact_mut(4) {
                if next() % 3 != 0 {
                    p[3] = 255;
                }
            }
            let [r, g, b, a] = next().to_le_bytes();
            let c = Rgba8::new(r, g, b, a);
            let alpha = next() as u8;
            let mut expect = row.clone();
            for p in expect.chunks_exact_mut(4) {
                blend_pix_plain_div(p, c.r, c.g, c.b, alpha);
            }
            blend_row_plain(&mut row, &c, alpha);
            assert_eq!(row, expect);
        }
    }

    #[test]
    fn plain_blend_sampled() {
        let mut rc = Recip::new();
        let mut s = 12345u32;
        for _ in 0..2_000_000 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let [a, b, c, d] = s.to_le_bytes();
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let [e, f, g, h] = s.to_le_bytes();
            let mut p = [a, b, c, d];
            let mut q = p;
            blend_pix_plain_div(&mut p, e, f, g, h);
            blend_pix_plain(&mut q, e, f, g, h, &mut rc);
            assert_eq!(p, q);
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    #[ignore]
    fn row_blend_speed() {
        let mut row = vec![255u8; 4 * 1000];
        let c = Rgba8::new(10, 200, 30, 255);
        let t = std::time::Instant::now();
        for i in 0..20000 {
            blend_row_plain(&mut row, &c, (i % 250 + 3) as u8);
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!("blend_row_plain: {:.3} ns/pixel", dt / 20e6 * 1e9);
        let mut rc = Recip::new();
        let t = std::time::Instant::now();
        for i in 0..20000 {
            for p in row.chunks_exact_mut(4) {
                blend_pix_plain_div(p, 10, 200, 30, (i % 250 + 3) as u8);
            }
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!("division blend: {:.3} ns/pixel {}", dt / 20e6 * 1e9, row[5]);
        let t = std::time::Instant::now();
        for i in 0..20000 {
            for p in row.chunks_exact_mut(4) {
                blend_pix_plain(p, 10, 200, 30, (i % 250 + 3) as u8, &mut rc);
            }
        }
        let dt = t.elapsed().as_secs_f64();
        eprintln!("cached blend: {:.3} ns/pixel {}", dt / 20e6 * 1e9, row[5]);
    }
}

#[cfg(test)]
mod opaque_cover_tests {
    use super::*;

    #[test]
    fn stripe_matches_three_separate_spans() {
        let ink = Rgba8::new(248, 34, 100, 255);
        for alpha in 0..=255 {
            let cover = OpaqueCover::new(alpha);
            // Non-multiples of eight exercise the overlapping AVX2 tail.
            for n in 0..=33 {
                let stride = n + 3;
                let mut buf = (0..stride * 3)
                    .map(|i| [i as u8, (255 - i) as u8, (i * 157) as u8, 255])
                    .collect::<Vec<_>>();
                let mut expected = buf.clone();
                for j in [0, 2] {
                    cover.blend(expected[1 + j * stride..1 + j * stride + n].as_flattened_mut(), &ink);
                }
                expected[1 + stride..1 + stride + n].fill([ink.r, ink.g, ink.b, 255]);
                cover.stripe(&mut buf[1..1 + 2 * stride + n], stride, &ink);
                assert_eq!(buf, expected, "length={n}, coverage={alpha}");
            }
        }
    }

    #[test]
    fn opaque_cover_matches_fixed_blender() {
        for a in 0..=255u8 {
            let cover = OpaqueCover::new(a);
            for channel in 0..=255u8 {
                let ink = Rgba8::new(channel, 255 - channel, channel.wrapping_mul(37), 255);
                let mut row = [0; 259 * 4];
                for (x, p) in row.chunks_exact_mut(4).enumerate() {
                    p.copy_from_slice(&[x as u8, x as u8, (x * 11) as u8, 255]);
                }
                let mut reference = row;
                for p in reference.chunks_exact_mut(4) {
                    if a == 255 {
                        set_pix(p, &ink);
                    } else {
                        blend_pix_plain_div(p, ink.r, ink.g, ink.b, a);
                    }
                }
                cover.blend(&mut row, &ink);
                assert_eq!(row, reference, "alpha={a} ink={ink:?}");
            }
        }
    }
}
