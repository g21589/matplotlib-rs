"""Regressions from the PR #18 review: deferred/lazy initialization must
not change results.

- A figure holding only figure-level text (no Axes) drew blank because
  the lazy ``fontManager`` never materialized, so the Rust core had an
  empty font list.
- ``Axes.clear()`` left the Python tick-result caches populated, so a
  later same-state ``_make_ticks`` returned pre-clear Tick views whose
  Rust handles were detached; modifying them had no effect.
- Submodules Matplotlib exposes as package attributes after pyplot is
  imported (``mpl.style``, ``mpl.font_manager``, ...) were missing.
"""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "python"


def run_fresh(test, code):
    env = dict(os.environ, PYTHONPATH=str(SOURCE), MPLBACKEND="Agg")
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env, text=True, capture_output=True, timeout=120)
    test.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class LazyFontManagerTests(unittest.TestCase):
    def test_figure_text_only_first_draw(self):
        # Fresh process: no Axes is ever created, so nothing but the
        # draw itself can materialize the font manager.
        run_fresh(self, """
            import numpy as np
            import matplotlib_rs.pyplot as plt
            from matplotlib_rs import font_manager as fm

            for make in (
                    lambda fig: fig.text(0.5, 0.5, "Hello World", fontsize=20),
                    lambda fig: fig.suptitle("Hello World", fontsize=20),
            ):
                fig = plt.figure()
                make(fig)
                fig.canvas.draw()
                buf = np.asarray(fig.canvas.buffer_rgba())
                assert (buf[..., :3] < 250).any(axis=2).sum() > 100, \\
                    "figure-level text drew blank"
                plt.close(fig)
            assert type(fm.fontManager) is fm.FontManager
        """)

    def test_text_free_figure_stays_lazy(self):
        run_fresh(self, """
            import matplotlib_rs.pyplot as plt
            from matplotlib_rs import font_manager as fm
            from matplotlib_rs.patches import Rectangle

            fig = plt.figure()
            fig.patches.append(Rectangle((0.2, 0.2), 0.5, 0.5))
            fig.canvas.draw()
            assert type(fm.fontManager) is fm._LazyFontManager
        """)


class DeferredSubmoduleTests(unittest.TestCase):
    def test_package_attributes_after_pyplot(self):
        # Matplotlib exposes these as mpl.<name> once pyplot is
        # imported; each must resolve (and work) on first access.
        run_fresh(self, """
            import datetime
            import os
            import matplotlib_rs as mpl
            import matplotlib_rs.pyplot as plt

            # style
            assert "ggplot" in mpl.style.available
            mpl.style.use("ggplot")
            assert mpl.rcParams["axes.facecolor"] == "#E5E5E5"
            with mpl.style.context("seaborn-v0_8-darkgrid"):
                assert mpl.rcParams["axes.grid"]
            mpl.style.use("default")

            # font_manager: paths, names, ttflist entries on disk
            path = mpl.font_manager.findfont("DejaVu Sans")
            assert os.path.exists(path), path
            assert "DejaVu Sans" in mpl.font_manager.get_font_names()
            ttflist = mpl.font_manager.fontManager.ttflist
            assert ttflist and all(os.path.exists(f.fname)
                                   for f in ttflist[:50])

            # units registry / date converter before any date plot
            converter = mpl.units.registry.get_converter(
                datetime.date(2024, 1, 1))
            assert converter is not None
            fig, ax = plt.subplots()
            ax.plot([datetime.date(2024, 1, 1),
                     datetime.date(2024, 1, 10)], [0, 1])
            ax.grid(True)
            fig.canvas.draw()
            assert ax.get_xticklabels()[0].get_text() == "2024-01-01"
            assert ax.get_xgridlines()[0].get_visible()
            plt.close(fig)

            # colors / colormaps on first access
            assert mpl.colors.to_rgba("red") == (1.0, 0.0, 0.0, 1.0)
            assert mpl.colormaps["viridis"].name == "viridis"
        """)


if __name__ == "__main__":
    unittest.main()
