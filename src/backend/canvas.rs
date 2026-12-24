//! The pixel buffer of `RendererAgg`, with its clear deferred.

use crate::agg::pixfmt::{PixfmtRgba32, Rgba8};

/// Clearing a large canvas and then filling it with the figure patch writes
/// every pixel twice.  A clear is therefore only noted: an opaque fill of
/// the whole canvas replaces it, and anything else that reaches the pixels
/// applies it first.
///
/// The buffer is private to this module, and `px` is the only way to it, so
/// no drawing code can see (or draw on) pixels whose clear is still pending.
pub struct Canvas {
    pixf: PixfmtRgba32,
    width: i32,
    height: i32,
    /// a clear not yet applied to the buffer
    pending: Option<Rgba8>,
    /// (x0, y0, x1, y1) known to be all of one colour: an opaque fill of
    /// that colour inside it (the Axes patch on the figure patch) changes
    /// nothing.  `px` forgets it, as its caller may draw anything.
    uniform: Option<([i32; 4], Rgba8)>,
}

impl Canvas {
    /// (the new buffer is zeroed memory that the system provides when it is
    /// first touched)
    pub fn new(width: u32, height: u32) -> Canvas {
        Canvas {
            pixf: PixfmtRgba32::new(width, height),
            width: width as i32,
            height: height as i32,
            pending: None,
            uniform: None,
        }
    }

    fn whole(&self) -> [i32; 4] {
        [0, 0, self.width, self.height]
    }

    /// Set every pixel to *c*.
    pub fn clear(&mut self, c: Rgba8) {
        self.pending = Some(c);
        self.uniform = Some((self.whole(), c));
    }

    /// The buffer, or None while a clear is pending (see `read`).
    pub fn settled(&self) -> Option<&[u8]> {
        self.pending.is_none().then_some(&self.pixf.buf[..])
    }

    fn flush(&mut self) {
        if let Some(c) = self.pending.take() {
            self.pixf.fill_rect(0, 0, self.width, self.height, &c);
        }
    }

    /// The pixels, to read or draw on.
    #[inline]
    pub fn px(&mut self) -> &mut PixfmtRgba32 {
        self.flush();
        self.uniform = None;
        &mut self.pixf
    }

    /// The buffer, to read only.
    pub fn read(&mut self) -> &[u8] {
        self.flush();
        &self.pixf.buf
    }

    /// Set the pixels of [x0, y0, x1, y1), which lies inside the canvas, to
    /// the opaque colour *c*.
    pub fn fill_opaque(&mut self, rect: [i32; 4], c: Rgba8) {
        debug_assert!(c.a == 255);
        if let Some((u, uc)) = self.uniform {
            if uc == c && rect[0] >= u[0] && rect[1] >= u[1] && rect[2] <= u[2] && rect[3] <= u[3] {
                return;
            }
        }
        if rect == self.whole() {
            self.pending = None;
        } else {
            self.flush();
        }
        self.pixf.fill_rect(rect[0], rect[1], rect[2], rect[3], &c);
        self.uniform = Some((rect, c));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 7;

    fn at(buf: &[u8], x: usize, y: usize) -> [u8; 4] {
        buf[(y * W + x) * 4..][..4].try_into().unwrap()
    }

    #[test]
    fn a_pending_clear_shows_in_every_access() {
        let (clear, ink) = (Rgba8::new(255, 255, 255, 0), Rgba8::new(9, 8, 7, 255));
        let mut c = Canvas::new(W as u32, 5);
        c.clear(clear);
        assert!(c.settled().is_none());
        assert_eq!(at(c.read(), 3, 3), [255, 255, 255, 0]);
        // a partial fill keeps the clear around it
        c.clear(clear);
        c.fill_opaque([1, 1, 3, 3], ink);
        assert_eq!(at(c.read(), 0, 0), [255, 255, 255, 0]);
        assert_eq!(at(c.read(), 1, 1), [9, 8, 7, 255]);
        assert_eq!(at(c.read(), 3, 3), [255, 255, 255, 0]);
        // a clear hides what was drawn before it
        c.clear(clear);
        assert_eq!(at(&c.px().buf, 1, 1), [255, 255, 255, 0]);
        // a fill of the whole canvas replaces the clear
        c.clear(clear);
        c.fill_opaque([0, 0, W as i32, 5], ink);
        assert!(c.settled().is_some());
        assert!(c.read().chunks(4).all(|p| p == [9, 8, 7, 255]));
    }

    #[test]
    fn a_fill_is_skipped_only_on_untouched_pixels_of_its_colour() {
        let ink = Rgba8::new(9, 8, 7, 255);
        let mut c = Canvas::new(W as u32, 5);
        c.fill_opaque([0, 0, W as i32, 5], ink);
        c.px().buf[4 * (2 * W + 2)] = 77;
        c.fill_opaque([1, 1, 4, 4], ink);
        assert!(c.read().chunks(4).all(|p| p == [9, 8, 7, 255]));
        // outside the last fill nothing is assumed
        c.px().buf[0] = 5;
        c.fill_opaque([1, 1, 4, 4], ink);
        c.fill_opaque([0, 0, 2, 2], ink);
        assert_eq!(at(c.read(), 0, 0), [9, 8, 7, 255]);
    }
}
