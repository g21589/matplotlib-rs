"""Regressions for per-frame cache growth and retained Agg figures."""
import gc
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import matplotlib_rs as mpl
import matplotlib_rs.pyplot as plt
from matplotlib_rs import colors, _foreign


class MemoryTests(unittest.TestCase):
    def test_cache_eviction_preserves_results(self):
        values = np.array([1., 10., 100.])
        font = (["sans-serif"], "normal", "normal", 400, "normal", 10., None, "dejavusans")
        first = _foreign._fontprops(font)
        for i in range(5000):
            color = (i / 5000., .5, 0)
            self.assertEqual(colors.to_rgba(color), color + (1.,))
            if i < 600:
                _foreign._fontprops((*font[:5], 10 + i * .01, *font[6:]))
                mpl._rs_scale_transform("log", (1.01 + i * .01, 1), values)
            self.assertLessEqual(len(colors._colors_full_map.cache), 4096)
            self.assertLessEqual(len(_foreign._FONTPROPS), 512)
            self.assertLessEqual(len(mpl._rs_scale_transforms), 128)
        self.assertEqual(colors.to_rgba("red"), (1., 0., 0., 1.))
        self.assertEqual(_foreign._fontprops(font), first)
        np.testing.assert_array_equal(mpl._rs_scale_transform("log", (10., 1), values),
                                      [0., 1., 2.])

    def test_closed_figures_and_data_released(self):
        def create(cache):
            fig, ax = plt.subplots(figsize=(3, 2))
            fig.canvas.set_redraw_cache(cache)
            x = np.arange(100_000)
            line, = ax.plot(x, np.sin(x / 1000))
            scatter = ax.scatter(x[::20], np.cos(x[::20] / 1000), s=1)
            ax.legend(["line", "scatter"])
            fig.canvas.draw()
            fig.canvas.draw()
            refs = [weakref.ref(o) for o in (fig, ax, fig.canvas, fig.canvas.get_renderer(),
                                             line, scatter, x, line.get_xydata())]
            plt.close(fig)
            return refs

        for cache in (False, True):
            with self.subTest(cache=cache):
                refs = [ref for _ in range(4) for ref in create(cache)]
                gc.collect()
                self.assertFalse([type(ref()) for ref in refs if ref() is not None])

    def test_native_artist_does_not_root_python_cycles(self):
        from matplotlib_rs.patches import Circle
        from matplotlib_rs.transforms import Affine2D

        def create(kind):
            fig, ax = plt.subplots(figsize=(2, 2), dpi=100)
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.set_axis_off()
            line, = ax.plot([0, 1], [.5, .5], color="red", linewidth=4)
            if kind == "patch":
                source = Circle((.5, .5), .22, facecolor="none", edgecolor="none")
                ax.add_patch(source)
                line.set_clip_path(source)
            else:
                source = Affine2D()
                source.figure = fig
                line.set_transform(source + ax.transData)
            fig.canvas.draw()
            gc.collect()
            first = np.asarray(fig.canvas.buffer_rgba()).copy()
            if kind == "patch":
                red = (first[:, :, 0] > 200) & (first[:, :, 1] < 80)
                self.assertTrue(55 < red.sum(axis=1).max() < 80)
                svg = io.BytesIO()
                fig.savefig(svg, format="svg")
                self.assertIn(b"<clipPath", svg.getvalue())
            else:
                # The reference must still follow live affine changes.
                source.translate(0, .2)
                fig.canvas.draw()
                self.assertFalse(np.array_equal(first, fig.canvas.buffer_rgba()))
            refs = [weakref.ref(o) for o in (fig, ax, line, source)]
            plt.close(fig)
            return refs

        for kind in ("patch", "transform"):
            with self.subTest(kind=kind):
                refs = create(kind)
                gc.collect()
                self.assertFalse([type(ref()) for ref in refs if ref() is not None])

    def test_replacing_an_affine_transform_between_draws(self):
        from matplotlib_rs.transforms import Affine2D, TransformWrapper
        fig, ax = plt.subplots(figsize=(2, 2))
        self.addCleanup(plt.close, fig)
        transform = TransformWrapper(Affine2D())
        ax.plot([0, 1], [0, 1], transform=transform + ax.transData)
        fig.canvas.draw()
        first = np.asarray(fig.canvas.buffer_rgba()).copy()
        old = weakref.ref(transform._child)
        transform.set(Affine2D().translate(.15, .05))
        gc.collect()
        self.assertIsNone(old())
        fig.canvas.draw()
        self.assertFalse(np.array_equal(first, fig.canvas.buffer_rgba()))

    def test_active_font_survives_font_file_eviction(self):
        from matplotlib_rs.ft2font import FT2Font
        source = Path(mpl.get_data_path(), "fonts/ttf/cmr10.ttf")
        with tempfile.TemporaryDirectory() as tmp:
            with self.subTest(font=str(source)):
                first = FT2Font(source)
                glyph = first.get_char_index(ord("A"))
                self.assertGreater(glyph, 0)
                for i in range(70):
                    filename = shutil.copyfile(source, Path(tmp, f"{i}.ttf"))
                    self.assertEqual(FT2Font(filename).get_char_index(ord("A")), glyph)
                self.assertEqual(first.get_char_index(ord("A")), glyph)

    def test_textbox_character_widths_are_bounded(self):
        from matplotlib_rs.text import Text
        from matplotlib_rs.transforms import Bbox
        text = Text(0, 0, "abc")
        # Avoid a separate font rasterization for every synthetic alphabet.
        text.get_window_extent = lambda: Bbox.from_bounds(0, 0, len(text.get_text()), 1)
        for i in range(160):
            text.set_fontsize(10 + i / 10)
            self.assertEqual(text._char_index_at(2), 2)
            self.assertLessEqual(len(Text._charsize_cache), 128)
        text.set_text("".join(chr(1024 + i) for i in range(600)))
        self.assertEqual(text._char_index_at(555), 555)
        self.assertTrue(all(len(widths) <= 512 for widths in Text._charsize_cache.values()))

    def test_custom_scale_registration_is_weak(self):
        t = mpl.transforms.Affine2D()
        key = mpl._rs_register_scale_transform(t)
        self.assertIs(mpl._rs_py_scale_transforms[key](), t)
        del t
        gc.collect()
        self.assertNotIn(key, mpl._rs_py_scale_transforms)


if __name__ == "__main__":
    unittest.main()
