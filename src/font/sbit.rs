//! Embedded bitmap strikes (`EBLC`/`EBDT`, or Apple's `bloc`/`bdat`), as
//! FreeType's `ttsbit.c` finds them: the strikes of a face, the strike that
//! `FT_Set_Char_Size` selects (`FT_Match_Size`), and whether and with which
//! metrics `FT_Load_Glyph` loads a glyph's bitmap from a strike
//! (`tt_sbit_decoder_load_image`, including the checks that make it fall
//! back to the outline).
//!
//! Only sizes and metrics are read; glyph images are not decoded.  Color
//! strikes (`CBLC`) and `sbix` are counted by `FT2Font.num_fixed_sizes` but
//! never selected here.

use super::sfnt::SfntFace;

/// A `BitmapSize` record of the `EBLC` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strike {
    /// offset of the strike's IndexSubTableArray in `EBLC`
    index_array: usize,
    /// number of IndexSubTables
    index_count: usize,
    pub x_ppem: u8,
    pub y_ppem: u8,
    pub bit_depth: u8,
}

/// `TT_SBit_MetricsRec` (pixels).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SbitMetrics {
    pub width: u8,
    pub height: u8,
    pub hori_bearing_x: i8,
    pub hori_bearing_y: i8,
    pub hori_advance: u8,
}

fn u16_at(d: &[u8], o: usize) -> Option<usize> {
    Some(u16::from_be_bytes(d.get(o..o + 2)?.try_into().ok()?) as usize)
}

fn u32_at(d: &[u8], o: usize) -> Option<usize> {
    Some(u32::from_be_bytes(d.get(o..o + 4)?.try_into().ok()?) as usize)
}

/// The `EBLC` (or `bloc`) table and its `EBDT` (or `bdat`) data, as
/// `tt_face_load_sbit` takes them; None if FreeType would use `CBLC`, `sbix`
/// or no strikes.
fn tables(sfnt: &SfntFace) -> Option<(&[u8], &[u8])> {
    if sfnt.table(b"CBLC").is_some() {
        return None;
    }
    let eblc = sfnt.table_data(b"EBLC").or_else(|| sfnt.table_data(b"bloc"))?;
    let ebdt = sfnt
        .table_data(b"CBDT")
        .or_else(|| sfnt.table_data(b"EBDT"))
        .or_else(|| sfnt.table_data(b"bdat"))
        .filter(|d| !d.is_empty())?;
    Some((eblc, ebdt))
}

/// The face's strikes (`available_sizes`).
pub fn strikes(sfnt: &SfntFace) -> Vec<Strike> {
    let Some((eblc, _)) = tables(sfnt) else { return Vec::new() };
    let (Some(version), Some(count)) = (u32_at(eblc, 0), u32_at(eblc, 4)) else { return Vec::new() };
    let known = [version & 0xFFFF_0000 == 0x2_0000, version & 0xFFFF == 0x200, version & 0xFFFF_0000 == 0x3_0000, version & 0xFFFF == 0x300];
    if !known.contains(&true) || count >= 0x10000 {
        return Vec::new();
    }
    let count = count.min((eblc.len() - 8) / 48);
    (0..count)
        .map(|i| {
            let s = 8 + 48 * i;
            Strike {
                index_array: u32_at(eblc, s).unwrap_or(0),
                index_count: u32_at(eblc, s + 8).unwrap_or(0),
                x_ppem: eblc[s + 44],
                y_ppem: eblc[s + 45],
                bit_depth: eblc[s + 46],
            }
        })
        .collect()
}

/// `FT_Match_Size` for `FT_Set_Char_Size` with equal width and height (in
/// 26.6 pixels): the first strike whose ppem is that size rounded to pixels.
pub fn match_size(sfnt: &SfntFace, scaled: i64) -> Option<Strike> {
    let px = (scaled + 32) & !63;
    if px == 0 {
        return None;
    }
    strikes(sfnt).into_iter().find(|s| s.y_ppem as i64 * 64 == px && s.x_ppem as i64 * 64 == px)
}

/// The metrics of `gid`'s bitmap in `strike`, or None where FreeType's
/// TrueType and CFF loaders use the outline instead (no bitmap for the
/// glyph, or one they cannot load).
pub fn glyph_metrics(sfnt: &SfntFace, strike: &Strike, gid: u32) -> Option<SbitMetrics> {
    let (eblc, ebdt) = tables(sfnt)?;
    // tt_sbit_decoder_init
    if strike.index_array > eblc.len() || strike.index_count > (eblc.len() - strike.index_array) / 8 {
        return None;
    }
    let mut d = Decoder { eblc, ebdt, strike, metrics: None, bitmap: None };
    d.load_image(gid as usize, 0, 0, 0).ok()?;
    d.metrics
}

/// `TT_SBitDecoderRec`, without the image: the current metrics and the
/// size of the allocated bitmap (None until allocated or if empty).
struct Decoder<'a> {
    eblc: &'a [u8],
    ebdt: &'a [u8],
    strike: &'a Strike,
    metrics: Option<SbitMetrics>,
    bitmap: Option<(usize, usize)>,
}

/// FreeType's errors here (all make a top-level glyph use its outline).
#[derive(Debug)]
struct Failed;

impl Decoder<'_> {
    /// `tt_sbit_decoder_load_metrics`.
    fn load_metrics(&mut self, d: &[u8], p: usize, big: bool) -> Result<(), Failed> {
        let m = d.get(p..p + if big { 8 } else { 5 }).ok_or(Failed)?;
        self.metrics = Some(SbitMetrics { height: m[0], width: m[1], hori_bearing_x: m[2] as i8, hori_bearing_y: m[3] as i8, hori_advance: m[4] });
        Ok(())
    }

    /// `tt_sbit_decoder_load_image`: find the glyph's image and load it.
    fn load_image(&mut self, gid: usize, x: i32, y: i32, depth: u32) -> Result<(), Failed> {
        if depth > 100 {
            return Err(Failed);
        }
        let eblc = self.eblc;
        let base = self.strike.index_array;
        let (start, offset) = (0..self.strike.index_count)
            .find_map(|k| {
                let p = base + 8 * k;
                let (first, last) = (u16_at(eblc, p)?, u16_at(eblc, p + 2)?);
                (first <= gid && gid <= last).then(|| u32_at(eblc, p + 4).map(|o| (first, o)))?
            })
            .ok_or(Failed)?;
        if offset > eblc.len() - base || base + offset + 8 > eblc.len() {
            return Err(Failed);
        }
        let mut p = base + offset;
        let index_format = u16_at(eblc, p).ok_or(Failed)?;
        let image_format = u16_at(eblc, p + 2).ok_or(Failed)?;
        let image_offset = u32_at(eblc, p + 4).ok_or(Failed)?;
        p += 8;
        let (image_start, image_end) = match index_format {
            1 => {
                p += 4 * (gid - start);
                let (a, b) = (u32_at(eblc, p).ok_or(Failed)?, u32_at(eblc, p + 4).ok_or(Failed)?);
                if a == b {
                    return Err(Failed);
                }
                (a, b)
            }
            2 => {
                eblc.get(p..p + 12).ok_or(Failed)?;
                let size = u32_at(eblc, p).ok_or(Failed)?;
                self.load_metrics(eblc, p + 4, true)?;
                (size * (gid - start), size * (gid - start) + size)
            }
            3 => {
                p += 2 * (gid - start);
                let (a, b) = (u16_at(eblc, p).ok_or(Failed)?, u16_at(eblc, p + 2).ok_or(Failed)?);
                if a == b {
                    return Err(Failed);
                }
                (a, b)
            }
            4 => {
                let n = u32_at(eblc, p).ok_or(Failed)?;
                p += 4;
                if p + 4 > eblc.len() || n > ((eblc.len() - p) >> 2) - 1 {
                    return Err(Failed);
                }
                let m = (0..n).find(|m| u16_at(eblc, p + 4 * m) == Some(gid)).ok_or(Failed)?;
                (u16_at(eblc, p + 4 * m + 2).ok_or(Failed)?, u16_at(eblc, p + 4 * m + 6).ok_or(Failed)?)
            }
            5 => {
                eblc.get(p..p + 16).ok_or(Failed)?;
                let size = u32_at(eblc, p).ok_or(Failed)?;
                self.load_metrics(eblc, p + 4, true)?;
                let n = u32_at(eblc, p + 12).ok_or(Failed)?;
                p += 16;
                if n > (eblc.len() - p) >> 1 {
                    return Err(Failed);
                }
                let m = (0..n).find(|m| u16_at(eblc, p + 2 * m) == Some(gid)).ok_or(Failed)?;
                (size * m, size * m + size)
            }
            _ => return Err(Failed),
        };
        if image_start > image_end {
            return Err(Failed);
        }
        self.load_bitmap(image_format, image_offset + image_start, image_end - image_start, x, y, depth)
    }

    /// `tt_sbit_decoder_load_bitmap` (and the checks of its loaders).
    fn load_bitmap(&mut self, format: usize, start: usize, size: usize, x: i32, y: i32, depth: u32) -> Result<(), Failed> {
        if size == 0 || start + size > self.ebdt.len() {
            return Err(Failed);
        }
        let data = &self.ebdt[start..start + size];
        let mut p = 0;
        match format {
            1 | 2 | 8 => {
                self.load_metrics(data, 0, false)?;
                p = 5;
            }
            6 | 7 | 9 => {
                self.load_metrics(data, 0, true)?;
                p = 8;
            }
            5 => {}
            _ => return Err(Failed),
        }
        let byte_aligned = match format {
            1 | 6 => true,
            2 | 7 => {
                // FreeType does not trust 2 and 7 when the image has the
                // size of byte-aligned rows (and not of bit-aligned ones)
                let m = self.metrics.ok_or(Failed)?;
                let (w, h) = (m.width as usize, m.height as usize);
                let bit_size = (w * h + 7) >> 3;
                let byte_size = h * ((w + 7) >> 3);
                bit_size < byte_size && byte_size == size - p
            }
            5 => false,
            8 => {
                if p + 1 > size {
                    return Ok(()); // (FreeType "fails" with no error here)
                }
                p += 1;
                false
            }
            _ => false,
        };
        if self.bitmap.is_none() {
            // tt_sbit_decoder_alloc_bitmap
            let m = self.metrics.ok_or(Failed)?;
            let w = m.width as usize;
            let pitch = match self.strike.bit_depth {
                1 => (w + 7) >> 3,
                2 => (w + 3) >> 2,
                4 => (w + 1) >> 1,
                8 => w,
                32 => w * 4,
                _ => return Err(Failed),
            };
            if m.height as usize * pitch != 0 {
                self.bitmap = Some((w, m.height as usize));
            }
        }
        let rest = &data[p..];
        if format == 8 || format == 9 {
            return self.load_compound(rest, x, y, depth);
        }
        // tt_sbit_decoder_load_byte_aligned / _bit_aligned (an empty bitmap
        // is not allocated, but has the size of the metrics)
        let Some((bit_width, bit_height)) = self.bitmap else {
            if byte_aligned {
                return Ok(());
            }
            let m = self.metrics.ok_or(Failed)?;
            return self.check_bits(rest, x, y, m.width as usize, m.height as usize, false);
        };
        self.check_bits(rest, x, y, bit_width, bit_height, byte_aligned)
    }

    /// The position and data size checks of the image loaders.
    fn check_bits(&self, rest: &[u8], x: i32, y: i32, bit_width: usize, bit_height: usize, byte_aligned: bool) -> Result<(), Failed> {
        let m = self.metrics.ok_or(Failed)?;
        let (w, h) = (m.width as usize, m.height as usize);
        if x < 0 || x as usize + w > bit_width || y < 0 || y as usize + h > bit_height {
            return Err(Failed);
        }
        let line_bits = w * self.strike.bit_depth as usize;
        let need = if byte_aligned { ((line_bits + 7) >> 3) * h } else { (line_bits * h + 7) >> 3 };
        if need > rest.len() {
            return Err(Failed);
        }
        Ok(())
    }

    /// `tt_sbit_decoder_load_compound`: every component must load; the
    /// metrics are the compound's, with the size of its bitmap.
    fn load_compound(&mut self, rest: &[u8], x: i32, y: i32, depth: u32) -> Result<(), Failed> {
        let saved = self.metrics.ok_or(Failed)?;
        if rest.len() < 2 {
            return Err(Failed);
        }
        let n = u16_at(rest, 0).ok_or(Failed)?;
        if 2 + 4 * n > rest.len() {
            return Err(Failed);
        }
        let mut result = Ok(());
        for k in 0..n {
            let c = 2 + 4 * k;
            let gid = u16_at(rest, c).ok_or(Failed)?;
            let (dx, dy) = (rest[c + 2] as i8 as i32, rest[c + 3] as i8 as i32);
            result = self.load_image(gid, x + dx, y + dy, depth + 1);
            if result.is_err() {
                break;
            }
        }
        let (w, h) = self.bitmap.unwrap_or((saved.width as usize, saved.height as usize));
        self.metrics = Some(SbitMetrics { width: w as u8, height: h as u8, ..saved });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_are_signed_where_freetype_reads_chars() {
        let strike = Strike { index_array: 0, index_count: 0, x_ppem: 12, y_ppem: 12, bit_depth: 1 };
        let mut d = Decoder { eblc: &[], ebdt: &[], strike: &strike, metrics: None, bitmap: None };
        d.load_metrics(&[10, 7, 0xFE, 0x0C, 8], 0, false).unwrap();
        assert_eq!(d.metrics, Some(SbitMetrics { height: 10, width: 7, hori_bearing_x: -2, hori_bearing_y: 12, hori_advance: 8 }));
        assert!(d.load_metrics(&[1, 2, 3, 4, 5], 0, true).is_err());
    }
}
