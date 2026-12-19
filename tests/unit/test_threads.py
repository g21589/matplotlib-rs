"""Figures and the objects of the Rust core can be used from any thread, as
in matplotlib 3.11.

A figure drawn in one thread can be saved in another, and renderers, fonts,
contour generators, triangulation finders and layout solvers made in one
thread can be used and released in another: matplotlib's objects allow it,
and releasing them elsewhere must neither raise (``sys.unraisablehook``) nor
leak them.  The renderer that a figure draw lends to the artists it draws is
the exception: it is only usable by the thread drawing (matplotlib-rs only).
"""
from pathlib import Path
import gc
import io
import sys
import threading
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs.pyplot as plt
from matplotlib_rs import artist as martist, font_manager, ft2font
import matplotlib_rs.tri as mtri
import numpy as np


def in_thread(fn, *args):
    """Run ``fn(*args)`` in a new thread; return its result or raise what it
    raised."""
    out = {}

    def run():
        try:
            out["value"] = fn(*args)
        except BaseException as e:  # (a panic of the Rust core is not an Exception)
            out["error"] = e
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def plot(i=1):
    fig, ax = plt.subplots()
    ax.plot(np.arange(10) * i, label="line")
    ax.set_title(f"figure {i}")
    ax.legend()
    return fig


class ThreadsTest(unittest.TestCase):
    def setUp(self):
        # (errors raised while releasing objects go to sys.unraisablehook)
        self.unraisable = []
        hook = sys.unraisablehook
        sys.unraisablehook = lambda u: self.unraisable.append(f"{u.exc_type.__name__}: {u.exc_value}")
        self.addCleanup(setattr, sys, "unraisablehook", hook)

    def tearDown(self):
        gc.collect()
        self.assertEqual(self.unraisable, [])

    def test_save_in_another_thread(self):
        fig = plot()
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        here = png(fig)
        self.assertEqual(in_thread(png, fig), here)
        # the canvas renderer of the draw above, used here again
        fig.canvas.draw()
        self.assertEqual(png(fig), here)
        self.assertEqual(in_thread(lambda: fig.canvas.buffer_rgba().tobytes()),
                         fig.canvas.buffer_rgba().tobytes())

    def test_figures_released_in_another_thread(self):
        def work(i):
            fig = plot(i)
            data = png(fig)
            plt.close(fig)
            return fig, data
        made = [in_thread(work, i) for i in range(3)]
        expected = []
        for i in range(3):
            fig = plot(i)
            expected.append(png(fig))
            plt.close(fig)
        self.assertEqual([data for fig, data in made], expected)
        # the figures, with their canvases and renderers, are released here
        ref = weakref.ref(made[0][0])
        del made, fig
        gc.collect()
        self.assertIsNone(ref())

    def test_figures_drawn_in_parallel_threads(self):
        expected = []
        for i in range(4):
            fig = plot(i)
            expected.append(png(fig))
            plt.close(fig)
        results = [None] * 4

        def work(i):
            for _ in range(3):
                fig = plot(i)
                results[i] = png(fig)
                plt.close(fig)
        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, expected)

    def test_font_in_another_thread(self):
        path = font_manager.findfont("DejaVu Sans")

        def render(font):
            font.clear()
            font.set_size(12, 72)
            xys = font.set_text("Thread")
            width_height = font.get_width_height()
            font.load_char(ord("T"))
            verts, codes = font.get_path()
            return (np.asarray(xys).tobytes(), width_height,
                    np.asarray(verts).tobytes(), np.asarray(codes).tobytes())
        font = ft2font.FT2Font(path)
        here = render(font)
        self.assertEqual(in_thread(render, font), here)
        made = in_thread(ft2font.FT2Font, path)
        self.assertEqual(render(made), here)
        del made, font
        # the fonts that text drawn in a thread cached for it
        in_thread(lambda: png(plot()))

    def test_contours_and_layouts_in_another_thread(self):
        x, y = np.meshgrid(np.linspace(-1, 1, 30), np.linspace(-1, 1, 20))
        z = np.exp(-x ** 2 - y ** 2)
        fig, (ax1, ax2) = plt.subplots(1, 2, layout="constrained")
        self.addCleanup(plt.close, fig)
        tri = mtri.Triangulation(x.ravel(), y.ravel())
        in_thread(ax1.contour, x, y, z)
        in_thread(ax2.tricontourf, tri, z.ravel())
        finder = in_thread(tri.get_trifinder)
        self.assertIs(tri.get_trifinder(), finder)
        self.assertEqual(finder([0.0, 0.5, 2.0], [0.0, -0.5, 0.0]).tolist(),
                         in_thread(finder, [0.0, 0.5, 2.0], [0.0, -0.5, 0.0]).tolist())
        self.assertEqual(finder(2.0, 0.0).tolist(), -1)
        here = png(fig)
        self.assertEqual(in_thread(png, fig), here)
        del tri, finder

    def test_parallel_draws_keep_their_renderers(self):
        """Artists drawn by Python get the renderer of their own draw while
        another thread draws.  (Figure draws are serialized by a lock, as in
        matplotlib, but Axes draws, as for blitting, are not.)"""
        a_drawing, b_drawing, a_done = (threading.Event() for _ in range(3))
        test = self

        class Step(martist.Artist):
            def __init__(self, wait=None, signal=None):
                super().__init__()
                self.wait, self.signal, self.got = wait, signal, None

            def draw(self, renderer):
                self.got = renderer
                if self.signal is not None:
                    self.signal.set()
                if self.wait is not None:
                    test.assertTrue(self.wait.wait(10))

        fig_a, ax_a = plt.subplots()
        fig_b, ax_b = plt.subplots()
        self.addCleanup(plt.close, fig_a)
        self.addCleanup(plt.close, fig_b)
        fig_a.canvas.draw()
        fig_b.canvas.draw()
        renderer_a = fig_a.canvas.get_renderer()
        renderer_b = fig_b.canvas.get_renderer()
        # A draws its Axes, waits inside the draw for B to be inside the draw
        # of its own, then draws its second artist while B's draw goes on
        first_a = Step(wait=b_drawing, signal=a_drawing)
        second_a = Step(signal=a_done)
        first_a.set_zorder(1)
        second_a.set_zorder(2)
        ax_a.add_artist(first_a)
        ax_a.add_artist(second_a)
        step_b = Step(wait=a_done, signal=b_drawing)
        ax_b.add_artist(step_b)

        def draw_b():
            self.assertTrue(a_drawing.wait(10))
            ax_b.draw(renderer_b)
        thread = threading.Thread(target=draw_b)
        thread.start()
        ax_a.draw(renderer_a)
        thread.join()
        self.assertIs(first_a.got, renderer_a)
        self.assertIs(second_a.got, renderer_a)
        self.assertIs(step_b.got, renderer_b)

    @unittest.skipUnless(plt.__name__.startswith("matplotlib_rs"), "matplotlib-rs only")
    def test_renderer_lent_by_a_draw(self):
        """The renderer that a draw gives the artists it draws can only be
        used by the drawing thread (from another thread, the draw could be
        using it at the same time)."""
        errors = []

        class Probe(martist.Artist):
            def draw(self, renderer):
                def use():
                    try:
                        renderer.get_canvas_width_height()
                        renderer.points_to_pixels(1)
                        renderer.draw_path(renderer.new_gc(), self.path, self.transform)
                    except RuntimeError as e:
                        errors.append(str(e))
                thread = threading.Thread(target=use)
                thread.start()
                thread.join()
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        probe = Probe()
        from matplotlib_rs.path import Path as MPath
        from matplotlib_rs.transforms import IdentityTransform
        probe.path = MPath([[10, 10], [100, 100]])
        probe.transform = IdentityTransform()
        ax.add_artist(probe)
        fig.canvas.draw()
        self.assertEqual(errors, ["the renderer of a draw in progress can only be used by the thread drawing"])


if __name__ == "__main__":
    unittest.main()
