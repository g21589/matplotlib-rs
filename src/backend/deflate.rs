//! A deflate compressor for the filtered rows of PNG images.
//!
//! These have long runs and short repeats at the same few distances, on which
//! zlib spends most of its time searching.  This one finds matches with short
//! hash chains, by eight bytes at a time, and looks one byte ahead, like
//! zlib's middle levels; the files are about as large as with zlib's default
//! level, in a fraction of the time.

/// The farthest a match can be.
const WINDOW: usize = 32 * 1024;
const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 258;
/// Only for shorter matches than this, the next byte is looked at too.
const LAZY: usize = 12;

const HASH_BITS: u32 = 14;
/// How many earlier places with the same hash to look at.
const MAX_CHAIN: usize = 8;
/// A match this long is taken without looking for a better one.
const NICE_MATCH: usize = 96;
/// The first and the last bytes of a match that are entered into the chains.
const INSERTED: usize = 24;

/// How many of the bytes before the data matches may begin in: more takes
/// longer to enter into the chains than it is worth.
pub const PRIMED: usize = 8 * 1024;

/// Tokens (literals and matches) per block.
const BLOCK_TOKENS: usize = 12 * 1024;

const LITERALS: usize = 286;
const DISTANCES: usize = 30;
const MAX_BITS: usize = 15;
const END: usize = 256;

/// No place (all others are nearer to one another).
const NOWHERE: u32 = 0;

/// Length of a match less 3 -> its symbol less 257.
static LENGTH_SYMBOL: [u8; 256] = length_symbols();
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] =
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];

const fn length_symbols() -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut len = 3usize;
    let mut s = 0usize;
    while len <= MAX_MATCH {
        while s < 28 && LENGTH_BASE[s + 1] as usize <= len {
            s += 1;
        }
        out[len - 3] = s as u8;
        len += 1;
    }
    out
}

/// The symbol, extra bits and their number for a distance less 1.
#[inline(always)]
fn distance_symbol(d: u32) -> (usize, u32, u32) {
    if d < 4 {
        return (d as usize, 0, 0);
    }
    let bits = 31 - d.leading_zeros(); // (>= 2)
    let extra = bits - 1;
    let symbol = 2 * bits + ((d >> extra) & 1);
    (symbol as usize, d & ((1 << extra) - 1), extra)
}

#[inline(always)]
fn load32(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(buf[at..at + 4].try_into().unwrap())
}

#[inline(always)]
fn load64(buf: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(buf[at..at + 8].try_into().unwrap())
}

#[inline(always)]
fn hash(v: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
}

/// How many bytes from `a` and from `b` (behind it) on are the same, at most `max`.
#[inline(always)]
fn match_length(buf: &[u8], a: usize, b: usize, max: usize) -> usize {
    let mut n = 0;
    while n + 8 <= max {
        let diff = load64(buf, a + n) ^ load64(buf, b + n);
        if diff != 0 {
            return n + (diff.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    while n < max && buf[a + n] == buf[b + n] {
        n += 1;
    }
    n
}

/// Bits, least significant first.
struct BitWriter {
    out: Vec<u8>,
    bits: u64,
    n: u32,
}

impl BitWriter {
    /// Add the `n` (at most 32) lowest bits of `v`, that has no others.
    #[inline(always)]
    fn put(&mut self, v: u32, n: u32) {
        self.bits |= u64::from(v) << self.n;
        self.n += n;
        if self.n >= 32 {
            self.out.extend_from_slice(&(self.bits as u32).to_le_bytes());
            self.bits >>= 32;
            self.n -= 32;
        }
    }

    /// Go on at the next byte.
    fn align(&mut self) {
        while self.n > 0 {
            self.out.push(self.bits as u8);
            self.bits >>= 8;
            self.n = self.n.saturating_sub(8);
        }
        self.bits = 0;
    }
}

/// The chains of the places with the same hash.
struct Matcher<'a> {
    buf: &'a [u8],
    /// The end of the data.
    end: usize,
    /// By hash: the last place + 1.
    head: Box<[u32; 1 << HASH_BITS]>,
    /// By place (modulo the window): the place + 1 before it.
    prev: Box<[u32; WINDOW]>,
}

impl Matcher<'_> {
    /// Enter the place `at`, and return the one + 1 before it.
    #[inline(always)]
    fn insert(&mut self, at: usize) -> u32 {
        let h = hash(load32(self.buf, at));
        let before = self.head[h];
        self.prev[at & (WINDOW - 1)] = before;
        self.head[h] = at as u32 + 1;
        before
    }

    /// The longest match (its length and distance) longer than `best` for
    /// `at`, which is entered; a length of 0 if there is none.
    #[inline(always)]
    fn find(&mut self, at: usize, mut best: usize, chain: usize) -> (usize, usize) {
        let max = (self.end - at).min(MAX_MATCH);
        if max < MIN_MATCH || max <= best {
            return (0, 0);
        }
        let mut next = self.insert(at);
        let buf = self.buf;
        let first = load32(buf, at);
        let mut found = (0, 0);
        for _ in 0..chain {
            if next == NOWHERE {
                break;
            }
            let from = next as usize - 1;
            if from + WINDOW < at || from >= at {
                break;
            }
            // (the last bytes a longer match has tell most others at once)
            if load32(buf, from + best - 3) == load32(buf, at + best - 3) && load32(buf, from) == first {
                let n = match_length(buf, at, from, max);
                if n > best {
                    best = n;
                    found = (n, at - from);
                    if n >= NICE_MATCH || n == max {
                        break;
                    }
                }
            }
            next = self.prev[from & (WINDOW - 1)];
        }
        found
    }
}

/// The tokens of a block, and how often each symbol comes in it.
struct Block {
    tokens: Vec<u32>,
    literals: [u32; LITERALS],
    distances: [u32; DISTANCES],
}

const MATCH: u32 = 1 << 31;

impl Block {
    #[inline(always)]
    fn literal(&mut self, b: u8) {
        self.literals[b as usize] += 1;
        self.tokens.push(u32::from(b));
    }

    #[inline(always)]
    fn matched(&mut self, len: usize, distance: usize) {
        let d = distance as u32 - 1;
        self.literals[257 + LENGTH_SYMBOL[len - 3] as usize] += 1;
        self.distances[distance_symbol(d).0] += 1;
        self.tokens.push(MATCH | ((len as u32 - 3) << 16) | d);
    }

    /// Write the block (whose data is `raw`), and empty it.
    fn write(&mut self, w: &mut BitWriter, raw: &[u8], last: bool) {
        self.literals[END] = 1;
        let lit = Code::<LITERALS>::new(&self.literals, MAX_BITS);
        let dist = Code::<DISTANCES>::new(&self.distances, MAX_BITS);
        let header = Header::new(&lit, &dist);
        let extra: u64 = (0..29).map(|s| u64::from(self.literals[257 + s]) * u64::from(LENGTH_EXTRA[s])).sum::<u64>()
            + (4..DISTANCES).map(|s| u64::from(self.distances[s]) * (s as u64 / 2 - 1)).sum::<u64>();
        let bits = |c: &[u32], lens: &[u8]| c.iter().zip(lens).map(|(&n, &l)| u64::from(n) * u64::from(l)).sum::<u64>();
        let dynamic = header.bits() + bits(&self.literals, &lit.lens) + bits(&self.distances, &dist.lens);
        let fixed = bits(&self.literals, &fixed_literals()) + bits(&self.distances, &[5; DISTANCES]);
        let stored = (raw.len() as u64 + raw.len() as u64 / 65535 * 5 + 5) * 8;
        if stored < fixed.min(dynamic) + extra {
            self.write_stored(w, raw, last);
        } else {
            w.put(u32::from(last), 1);
            if fixed <= dynamic {
                w.put(1, 2);
                self.write_tokens(w, &Code::from_lens(fixed_literals()), &Code::from_lens([5; DISTANCES]));
            } else {
                w.put(2, 2);
                header.write(w);
                self.write_tokens(w, &lit, &dist);
            }
        }
        self.tokens.clear();
        self.literals.fill(0);
        self.distances.fill(0);
    }

    fn write_tokens<const L: usize>(&self, w: &mut BitWriter, lit: &Code<L>, dist: &Code<DISTANCES>) {
        for &t in &self.tokens {
            if t & MATCH == 0 {
                w.put(u32::from(lit.codes[t as usize]), u32::from(lit.lens[t as usize]));
                continue;
            }
            let len = (t >> 16) & 0xff;
            let s = LENGTH_SYMBOL[len as usize] as usize;
            let n = u32::from(lit.lens[257 + s]);
            let more = len + 3 - u32::from(LENGTH_BASE[s]);
            w.put(u32::from(lit.codes[257 + s]) | (more << n), n + u32::from(LENGTH_EXTRA[s]));
            let (s, more, extra) = distance_symbol(t & 0x7fff);
            let n = u32::from(dist.lens[s]);
            w.put(u32::from(dist.codes[s]) | (more << n), n + extra);
        }
        w.put(u32::from(lit.codes[END]), u32::from(lit.lens[END]));
    }

    fn write_stored(&self, w: &mut BitWriter, raw: &[u8], last: bool) {
        let n = raw.len().div_ceil(65535).max(1);
        for i in 0..n {
            let part = &raw[i * 65535..((i + 1) * 65535).min(raw.len())];
            w.put(u32::from(last && i + 1 == n), 3);
            w.align();
            w.out.extend_from_slice(&(part.len() as u16).to_le_bytes());
            w.out.extend_from_slice(&(!(part.len() as u16)).to_le_bytes());
            w.out.extend_from_slice(part);
        }
    }
}

/// The code of blocks without one of their own (that has two symbols which
/// never come).
fn fixed_literals() -> [u8; LITERALS + 2] {
    let mut lens = [8u8; LITERALS + 2];
    lens[144..256].fill(9);
    lens[256..280].fill(7);
    lens
}

/// A Huffman code: the length and the bits (first bit lowest) of each symbol.
struct Code<const N: usize> {
    lens: [u8; N],
    codes: [u16; N],
}

impl<const N: usize> Code<N> {
    /// The best code for symbols that come this often, with at most `limit`
    /// bits.
    fn new(counts: &[u32; N], limit: usize) -> Self {
        // The symbols used, the rarest first: (count, symbol).
        let mut used = [(0u32, 0u16); N];
        let mut n = 0;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                used[n] = (c, s as u16);
                n += 1;
            }
        }
        let used = &mut used[..n];
        used.sort_unstable();
        let mut lens = [0u8; N];
        if n < 2 {
            // (some decoders want a complete code, which has two symbols)
            let s = used.first().map_or(0, |u| u.1 as usize);
            lens[s] = 1;
            lens[usize::from(s == 0)] = 1;
            return Self::from_lens(lens);
        }
        // Join the two rarest again and again: the symbols and the joined ones
        // are both in order.  `parent` of node i: symbols, then joined ones.
        let mut weight = [0u32; N];
        let mut parent = [[0u16; N]; 2];
        let (mut leaf, mut node) = (0, 0);
        for made in 0..n - 1 {
            let mut sum = 0;
            for _ in 0..2 {
                if leaf < n && (node >= made || used[leaf].0 <= weight[node]) {
                    sum += used[leaf].0;
                    parent[0][leaf] = made as u16;
                    leaf += 1;
                } else {
                    sum += weight[node];
                    parent[1][node] = made as u16;
                    node += 1;
                }
            }
            weight[made] = sum;
        }
        // How many symbols have each length: from the root (the last) down.
        let mut depth = [0u8; N];
        let mut count = [0usize; 64];
        for i in (0..n - 1).rev() {
            depth[i] = if i == n - 2 { 0 } else { depth[parent[1][i] as usize] + 1 };
        }
        for i in 0..n {
            count[(depth[parent[0][i] as usize] as usize + 1).min(limit)] += 1;
        }
        // Too long ones were cut to the limit: make room for them.
        let mut total: usize = (1..=limit).map(|l| count[l] << (limit - l)).sum();
        while total > 1 << limit {
            count[limit] -= 1;
            for l in (1..limit).rev() {
                if count[l] > 0 {
                    count[l] -= 1;
                    count[l + 1] += 2;
                    break;
                }
            }
            total -= 1;
        }
        let mut i = 0;
        for l in (1..=limit).rev() {
            for _ in 0..count[l] {
                lens[used[i].1 as usize] = l as u8;
                i += 1;
            }
        }
        Self::from_lens(lens)
    }

    fn from_lens(lens: [u8; N]) -> Self {
        let mut count = [0u16; MAX_BITS + 1];
        for &l in &lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut next = [0u16; MAX_BITS + 2];
        for l in 1..=MAX_BITS {
            next[l + 1] = (next[l] + count[l]) << 1;
        }
        let mut codes = [0u16; N];
        for (code, &l) in codes.iter_mut().zip(&lens) {
            if l > 0 {
                *code = next[l as usize].reverse_bits() >> (16 - l);
                next[l as usize] += 1;
            }
        }
        Code { lens, codes }
    }
}

/// The codes of a block, as it begins with them.
struct Header {
    /// (symbol, extra bits)
    lengths: Vec<(u8, u8)>,
    literals: usize,
    distances: usize,
    code: Code<19>,
    counts: [u32; 19],
    /// How many lengths of `code` are written.
    n: usize,
}

const LENGTH_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

fn repeat_bits(symbol: u8) -> u32 {
    match symbol {
        16 => 2,
        17 => 3,
        18 => 7,
        _ => 0,
    }
}

impl Header {
    fn new(lit: &Code<LITERALS>, dist: &Code<DISTANCES>) -> Self {
        let used = |lens: &[u8], least: usize| lens.iter().rposition(|&l| l > 0).map_or(least, |i| (i + 1).max(least));
        let (literals, distances) = (used(&lit.lens, 257), used(&dist.lens, 1));
        let mut all = [0u8; LITERALS + DISTANCES];
        all[..literals].copy_from_slice(&lit.lens[..literals]);
        all[literals..literals + distances].copy_from_slice(&dist.lens[..distances]);
        let all = &all[..literals + distances];
        let mut lengths = Vec::with_capacity(all.len());
        let mut i = 0;
        while i < all.len() {
            let l = all[i];
            let mut run = all[i..].iter().take_while(|&&x| x == l).count();
            i += run;
            if l != 0 {
                lengths.push((l, 0));
                run -= 1;
            }
            while run >= 3 {
                let n = run.min(if l != 0 { 6 } else { 138 });
                lengths.push(match (l, n) {
                    (0, 11..) => (18, n as u8 - 11),
                    (0, _) => (17, n as u8 - 3),
                    _ => (16, n as u8 - 3),
                });
                run -= n;
            }
            lengths.extend((0..run).map(|_| (l, 0)));
        }
        let mut counts = [0u32; 19];
        for &(s, _) in &lengths {
            counts[s as usize] += 1;
        }
        let code = Code::new(&counts, 7);
        let n = LENGTH_ORDER.iter().rposition(|&s| code.lens[s] > 0).map_or(4, |i| (i + 1).max(4));
        Header { lengths, literals, distances, code, counts, n }
    }

    fn bits(&self) -> u64 {
        14 + 3 * self.n as u64
            + (0..19).map(|s| u64::from(self.counts[s]) * (u64::from(self.code.lens[s]) + u64::from(repeat_bits(s as u8)))).sum::<u64>()
    }

    fn write(&self, w: &mut BitWriter) {
        w.put(self.literals as u32 - 257, 5);
        w.put(self.distances as u32 - 1, 5);
        w.put(self.n as u32 - 4, 4);
        for &s in &LENGTH_ORDER[..self.n] {
            w.put(u32::from(self.code.lens[s]), 3);
        }
        for &(s, more) in &self.lengths {
            w.put(u32::from(self.code.codes[s as usize]), u32::from(self.code.lens[s as usize]));
            w.put(u32::from(more), repeat_bits(s));
        }
    }
}

/// Deflate `buf[start..]`, of which matches may begin up to [`PRIMED`] bytes
/// before `start`.  The result ends with the last block of a stream if `last`, else
/// on a byte boundary with an empty stored block (zlib's sync flush).
pub fn deflate(buf: &[u8], start: usize, last: bool) -> Vec<u8> {
    let buf = &buf[start.saturating_sub(PRIMED)..];
    let start = start.min(PRIMED);
    let end = buf.len();
    let mut m = Matcher {
        buf,
        end,
        head: vec![NOWHERE; 1 << HASH_BITS].into_boxed_slice().try_into().unwrap(),
        prev: vec![NOWHERE; WINDOW].into_boxed_slice().try_into().unwrap(),
    };
    let mut w = BitWriter { out: Vec::with_capacity((end - start) / 4 + 64), bits: 0, n: 0 };
    // (a block ends after a match, with the literals the search for it left)
    let tokens = Vec::with_capacity(BLOCK_TOKENS + LAZY);
    let mut block = Block { tokens, literals: [0; LITERALS], distances: [0; DISTANCES] };
    // Places nearer to the end than this are not entered.
    let last_entry = end.saturating_sub(MIN_MATCH);
    let mut at = 0;
    while at < start.min(last_entry) {
        at += enter_run(&mut m, at, start.min(last_entry));
    }
    at = start;
    let mut block_start = start;
    while at < end {
        let (mut len, mut distance) = m.find(at, MIN_MATCH - 1, MAX_CHAIN);
        if len == 0 {
            block.literal(buf[at]);
            at += 1;
        } else {
            // Is there a longer one from the next byte on?
            let mut entered = at + 1;
            while len < LAZY && at + 1 < end {
                let (n, d) = m.find(at + 1, len, MAX_CHAIN / 2);
                entered = at + 2;
                if n <= len {
                    break;
                }
                block.literal(buf[at]);
                at += 1;
                (len, distance) = (n, d);
            }
            block.matched(len, distance);
            at += len;
            let to = at.min(last_entry);
            if at > entered + 2 * INSERTED {
                for p in entered..(entered + INSERTED).min(to) {
                    m.insert(p);
                }
                entered = at - INSERTED;
            }
            for p in entered..to {
                m.insert(p);
            }
        }
        if block.tokens.len() >= BLOCK_TOKENS {
            block.write(&mut w, &buf[block_start..at], last && at == end);
            block_start = at;
        }
    }
    if block_start < end || (last && start == end) {
        block.write(&mut w, &buf[block_start..end], last);
    }
    if !last {
        w.put(0, 3);
        w.align();
        w.out.extend_from_slice(&[0, 0, 0xff, 0xff]);
    }
    w.align();
    w.out
}

/// Enter the places from `at` on (one, or of a run only some), and return how
/// many these are.
#[inline(always)]
fn enter_run(m: &mut Matcher<'_>, at: usize, to: usize) -> usize {
    m.insert(at);
    if at + 9 <= to && load64(m.buf, at) == load64(m.buf, at + 1) {
        let n = match_length(m.buf, at + 1, at, (to - at - 1).min(MAX_MATCH));
        if n > 2 * INSERTED {
            return n - INSERTED;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use zlib_rs::{Inflate, InflateFlush, Status};

    fn inflate(data: &[u8], len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len + 1];
        let mut d = Inflate::new(false, 15);
        let status = d.decompress(data, &mut out, InflateFlush::Finish);
        assert!(matches!(status, Ok(Status::StreamEnd)), "{status:?}");
        assert_eq!(d.total_in() as usize, data.len());
        out.truncate(d.total_out() as usize);
        out
    }

    /// `n` bytes that follow each other in one of several ways.
    fn bytes(kind: u32, n: usize) -> Vec<u8> {
        let mut x = 0x1234_5678u32 ^ kind;
        let mut random = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x >> 8
        };
        let mut out = Vec::with_capacity(n + 300);
        while out.len() < n {
            let r = random();
            match kind {
                0 => out.push(r as u8),
                1 => out.push(0),
                2 => out.push((r % 3) as u8),
                // Few values, and runs of all lengths.
                3 => out.extend(std::iter::repeat_n((r % 7) as u8, random() as usize % 300)),
                // Repeats at all distances.
                4 if out.len() > 10 => {
                    let from = out.len() - 1 - random() as usize % (out.len() - 1).min(40_000);
                    for i in 0..r as usize % 280 {
                        out.push(out[from + i]);
                    }
                }
                4 => out.push(r as u8),
                // Counts that would give very long codes.
                5 => out.push((r % 0x1_0000).leading_zeros() as u8 * 3),
                // Literals that need nine bits in the fixed code, and few of them.
                _ => out.extend((144..=255).take(r as usize % 5)),
            }
        }
        out.truncate(n);
        out
    }

    #[test]
    fn round_trip() {
        for kind in 0..7 {
            for n in [0, 1, 2, 3, 4, 5, 8, 9, 100, 257, 258, 259, 260, 5000, 32_767, 32_768, 32_769, 70_000, 400_000] {
                let data = bytes(kind, n);
                let whole = deflate(&data, 0, true);
                assert!(inflate(&whole, n) == data, "kind {kind}, {n} bytes");
                assert!(whole.len() <= n + n / 1000 + 32, "kind {kind}: {n} bytes became {}", whole.len());
                // In strips, that together are one stream.
                for strip in [1000, 33_000] {
                    let mut out = Vec::new();
                    if n / strip > 50 {
                        continue;
                    }
                    let mut start = 0;
                    loop {
                        let end = (start + strip).min(n);
                        out.extend_from_slice(&deflate(&data[..end], start, end == n));
                        start = end;
                        if end == n {
                            break;
                        }
                    }
                    assert!(inflate(&out, n) == data, "kind {kind}, {n} bytes in strips of {strip}");
                }
            }
        }
    }

    #[test]
    fn long_codes_are_cut() {
        // Fibonacci numbers give the longest codes there are.
        let mut counts = [0u32; LITERALS];
        let (mut a, mut b) = (1u32, 1u32);
        for c in counts.iter_mut().take(40) {
            *c = a;
            (a, b) = (b, a + b);
        }
        for limit in [7, MAX_BITS] {
            let code = Code::new(&counts, limit);
            assert!(code.lens.iter().all(|&l| l as usize <= limit));
            // (the code is complete)
            let sum: u32 = code.lens.iter().filter(|&&l| l > 0).map(|&l| 1 << (limit - l as usize)).sum();
            assert_eq!(sum, 1 << limit);
            assert!(code.lens[..40].windows(2).all(|l| l[0] >= l[1]));
        }
    }

    #[test]
    fn lengths_and_distances() {
        for len in 3..=MAX_MATCH {
            let s = LENGTH_SYMBOL[len - 3] as usize;
            let base = LENGTH_BASE[s] as usize;
            assert!(base <= len && len - base < 1 << LENGTH_EXTRA[s]);
        }
        let mut next = 0;
        for d in 0..WINDOW as u32 {
            let (s, more, extra) = distance_symbol(d);
            assert!(s < DISTANCES && more < 1 << extra);
            assert_eq!(extra, (s as u32 / 2).saturating_sub(1));
            if more == 0 {
                assert_eq!(s, next);
                next += 1;
            }
        }
        assert_eq!(next, DISTANCES);
    }
}
