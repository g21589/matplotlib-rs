//! Port of matplotlib's artist model (figure, axes, axis, lines, text, ...).

pub mod arrow;
pub mod artist;
pub mod axes;
pub mod axis;
pub mod batch;
pub mod collections;
pub mod colors;
pub mod contour2014;
pub mod figure;
pub mod fonts;
pub mod hatch;
pub mod image;
pub mod kiwi;
pub mod legend;
pub mod lines;
pub mod logticker;
pub mod markers;
mod mass_ticks;
pub mod mathtext;
pub mod patches;
pub mod path;
pub mod pyfmt;
pub mod rc;
pub mod renderer;
pub mod scale;
pub mod stream;
pub mod text;
pub mod ticker;
pub mod tight_layout;
pub mod transforms;
pub mod tri;

/// A fast, non-cryptographic hasher (FxHash-style) for internal caches
/// keyed by short strings and small tuples, where the default SipHash
/// dominates the lookup cost.  Not for untrusted keys.
#[derive(Default)]
pub struct FastHasher {
    hash: u64,
}

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        let mut h = self.hash;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(SEED);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(SEED);
        }
        self.hash = h;
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        self.hash = (self.hash.rotate_left(5) ^ n).wrapping_mul(SEED);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n as u64);
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.write_u64(n as u64);
    }
}

pub type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;
