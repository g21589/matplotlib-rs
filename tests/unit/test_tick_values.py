"""The values ticks hold, of the types and in the forms matplotlib 3.11's
ticks hold them.

The locations are those the locators give (float64 arrays, the ints of
``set_xticks([0, 1])`` and of categories, a Python locator's own list), and
the formatters get them so too: ``str(1)`` labels "1", not "1.0".  The line
data and label positions are those ``Tick.__init__`` and then
``update_position`` give (lists until the tick has a location, then the tuple
``(loc,)``).  The colours are those the tick parameters or rcParams give
("black", not its RGBA), the latest given holding, and a grid colour with an
alpha channel gives it to the grid line unless an alpha is given with it.
The expected values below are matplotlib 3.11's.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import matplotlib_rs.pyplot as plt
import matplotlib_rs.ticker as mticker


def rep(v):
    """*v* with the types of its parts, e.g. "tuple(float64:-2.0, int:0)"."""
    if isinstance(v, (tuple, list)):
        return type(v).__name__ + "(" + ", ".join(rep(x) for x in v) + ")"
    return f"{type(v).__name__}:{v}"


class ListLocator(mticker.Locator):
    def __call__(self):
        return [1, 2.5, 4]


class TickValuesTest(unittest.TestCase):
    def subplots(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        ax.plot([0, 10], [0, 1])
        return fig, ax

    def assertTick(self, tick, loc, x=True):
        """*tick* is at *loc* (its repr) on an x (y) axis."""
        self.assertEqual(rep(tick.get_loc()), loc)
        along = f"tuple({loc})"
        p1, p2 = (f"tuple({loc}, int:0)", f"tuple({loc}, int:1)") if x else \
                 (f"tuple(int:0, {loc})", f"tuple(int:1, {loc})")
        self.assertEqual(rep(tick.label1.get_position()), p1)
        self.assertEqual(rep(tick.label2.get_position()), p2)
        across = ("list(int:0)", "list(int:1)", "list(int:0, int:1)")
        for line, other in zip((tick.tick1line, tick.tick2line, tick.gridline), across):
            data = (along, other) if x else (other, along)
            self.assertEqual(rep(line.get_data()), f"tuple({data[0]}, {data[1]})")

    def test_positions_and_data(self):
        fig, ax = self.subplots()
        held = ax.xaxis.get_major_ticks(2)  # (no location yet)
        self.assertEqual(rep(held[1].get_loc()), "int:0")
        self.assertEqual(rep(held[1].label1.get_position()), "tuple(int:0, int:0)")
        self.assertEqual(rep(held[1].tick1line.get_data()), "tuple(list(int:0), list(int:0))")
        self.assertEqual(rep(held[1].gridline.get_xdata()), "list(int:0, int:0)")
        fig.canvas.draw()
        # (the held ticks are those the draw moved, the second to 0.0: its
        # tick lines read the tuple, though their Rust data stays the same)
        self.assertTick(held[0], "float64:-2.0")
        self.assertTick(held[1], "float64:0.0")
        self.assertTick(ax.xaxis.get_major_ticks()[2], "float64:2.0")
        self.assertTick(ax.yaxis.get_major_ticks()[1], "float64:0.0", x=False)

    def test_location_types(self):
        fig, ax = self.subplots()
        ax.set_xticks([0., 5., 10.])
        fig.canvas.draw()
        held = ax.xaxis.get_major_ticks()
        self.assertTick(held[1], "float64:5.0")
        # (the same values as ints: the ticks hold ints, though they stay put)
        ax.set_xticks([0, 5, 10])
        fig.canvas.draw()
        self.assertTick(held[1], "int64:5")
        ax.xaxis.set_major_locator(ListLocator())
        fig.canvas.draw()
        ticks = ax.xaxis.get_major_ticks()
        self.assertEqual([rep(t.get_loc()) for t in ticks[:3]],
                         ["int:1", "float:2.5", "int:4"])
        self.assertTick(ticks[2], "int:4")

    def test_formatters_get_typed_locations(self):
        cases = {
            "ints": (lambda ax: ax.set_xticks([1, 2, 3]), ["1", "2", "3"]),
            "float32": (lambda ax: ax.set_xticks(np.array([0.1, 0.2], np.float32)),
                        ["0.1", "0.2"]),
            "floats": (lambda ax: ax.set_xticks([1., 2.]), ["1.0", "2.0"]),
            "python locator": (lambda ax: ax.xaxis.set_major_locator(ListLocator()),
                               ["1", "2.5", "4"]),
            "categories": (lambda ax: ax.bar(["a", "b"], [1, 2]), ["0", "1"]),
        }
        for name, (setup, labels) in cases.items():
            with self.subTest(name):
                fig, ax = plt.subplots()
                self.addCleanup(plt.close, fig)
                setup(ax)
                ax.xaxis.set_major_formatter(lambda x, pos: str(x))
                fig.canvas.draw()
                self.assertEqual([t.get_text() for t in ax.get_xticklabels()], labels)
        fig, ax = self.subplots()
        ax.set_xticks([1, 3], minor=True)  # (minor ticks: an array of ints)
        ax.xaxis.set_minor_formatter("{x}")
        fig.canvas.draw()
        self.assertEqual([t.get_text() for t in ax.xaxis.get_minorticklabels()], ["1", "3"])

    def test_colours(self):
        fig, ax = self.subplots()
        fig.canvas.draw()
        t = ax.xaxis.get_major_ticks()[0]

        def colours():
            return (t.tick1line.get_color(), t.tick1line.get_markeredgecolor(),
                    t.tick2line.get_color(), t.label1.get_color(), t.gridline.get_color())

        self.assertEqual(colours(), ("black", "black", "black", "black", "#b0b0b0"))
        ax.tick_params(colors="tab:red", grid_color="0.5")
        self.assertEqual(colours(), ("tab:red", "tab:red", "tab:red", "tab:red", "0.5"))
        # (the same colours given again otherwise: the latest given holds)
        ax.tick_params(colors="#d62728", grid_color=(0.5, 0.5, 0.5))
        self.assertEqual(colours(), ("#d62728",) * 4 + ((0.5, 0.5, 0.5),))
        # (a colour set on the line itself holds until tick parameters set it)
        t.tick1line.set_color((0.8392156862745098, 0.15294117647058825,
                               0.1568627450980392))
        fig.canvas.draw()
        self.assertEqual(t.tick1line.get_color(),
                         (0.8392156862745098, 0.15294117647058825, 0.1568627450980392))
        ax.tick_params(which="minor", color="tab:red")
        self.assertEqual(t.tick1line.get_color()[0], 0.8392156862745098)
        ax.tick_params(color="tab:red")
        self.assertEqual(t.tick1line.get_color(), "tab:red")
        ax.tick_params(color="none", labelcolor="none")
        self.assertEqual(colours()[:4], ("none",) * 4)

    def test_grid_alpha_from_colour(self):
        with plt.rc_context({"grid.alpha": 0.5}):
            cases = {
                "rgba": ({"color": (1, 0, 0, 1)}, (1, 0, 0), 1),
                "hex rgba": ({"color": "#ff000080"}, (1, 0, 0), 128 / 255),
                "colour and alpha": ({"color": ("red", 0.3)}, (1, 0, 0), 0.3),
                "alias": ({"c": (1, 0, 0, 0.25)}, (1, 0, 0, 0.25), 0.5),
                "with alpha": ({"color": (1, 0, 0, 0.25), "alpha": 0.7}, (1, 0, 0, 0.25), 0.7),
                "none": ({"color": "none"}, "none", 0.5),
                "rgb": ({"color": (0, 0, 1)}, (0, 0, 1), 0.5),
            }
            for name, (kw, colour, alpha) in cases.items():
                with self.subTest(name):
                    fig, ax = self.subplots()
                    ax.grid(**kw)
                    fig.canvas.draw()
                    line = ax.xaxis.get_major_ticks()[0].gridline
                    self.assertEqual(line.get_color(), colour)
                    self.assertAlmostEqual(line.get_alpha(), alpha)
                    # (a colour without one leaves the alpha)
                    ax.grid(color="blue")
                    self.assertEqual((line.get_color(), line.get_alpha()), ("blue", alpha))


if __name__ == "__main__":
    unittest.main()
