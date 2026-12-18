"""Check the cold import path in separate Python interpreters."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "python"


class StartupTests(unittest.TestCase):
    def run_fresh(self, code, *, backend="Agg", config="", font_cache=False):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PYTHONPATH=str(SOURCE), MPLCONFIGDIR=tmp)
            env.pop("MATPLOTLIBRC", None)
            if backend is None:
                env.pop("MPLBACKEND", None)
            else:
                env["MPLBACKEND"] = backend
            if config:
                Path(tmp, "matplotlibrc").write_text(config)
            if font_cache:  # as the first run leaves it
                subprocess.run([sys.executable, "-c", "import matplotlib_rs.font_manager"],
                               cwd=tmp, env=env, check=True, capture_output=True, timeout=60)
            result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                                    cwd=tmp, env=env, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_alias_bootstrap_and_first_plot(self):
        self.run_fresh("""
            import sys
            import matplotlib_rs as m
            m.install()
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib_rs.pyplot as direct
            assert plt is direct and m is matplotlib
            assert plt.__spec__.name == "matplotlib_rs.pyplot"
            assert m.get_backend(auto_select=False) == plt.get_backend() == "Agg"
            assert m.__version_info__[:3] == tuple(map(int, m.__version__.split(".")))
            assert m.__version_info__.releaselevel == "final"
            assert m.get_data_path().endswith("mpl-data")
            assert "rcParams" in dir(m)
            numbers = plt.get_fignums
            assert numbers() == []
            assert "numpy" not in sys.modules
            assert sys.modules["matplotlib_rs._mplrs"] is m._mplrs
            renderer = m._mplrs.RendererAgg(640, 480, 100)
            renderer.clear()
            assert "numpy" not in sys.modules
            assert "matplotlib_rs.axes" not in sys.modules
            fig, ax = plt.subplots()
            ax.plot([0, 1])
            fig.canvas.draw()
            assert len(fig.canvas.buffer_rgba().tobytes()) == 640 * 480 * 4
            assert m.rcParams is plt.rcParams
            assert not m.rcParams["backend_fallback"]
            assert numbers() == [fig.number]
            plt.close(fig)
            assert numbers() == []
        """, backend=None)

    def test_first_plot_defers_imports(self):
        # Modules that matplotlib imports with its own but that plotting does
        # not use are imported when first used, and are still found in the
        # namespaces of matplotlib's modules (see _api.deferred_imports).
        self.run_fresh("""
            import datetime
            # (units imports decimal, as matplotlib's does; in a Python built
            # without the C _decimal, its Python version imports locale)
            import decimal
            import importlib
            import io
            import pickle
            import sys
            import numpy as np
            deferred = {"difflib", "gzip", "importlib.resources", "locale",
                        "matplotlib_rs.dates", "numpy.ma", "packaging.version",
                        "plistlib", "pprint", "shlex", "shutil", "socket",
                        "subprocess", "tempfile", "uuid"}
            deferred -= set(sys.modules)  # (any that Python, numpy or decimal imported)
            import matplotlib_rs as m
            m.install()
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            ax.plot([1, 2, 3], [1, 4, 9])
            fig.canvas.draw()
            fig.savefig(io.BytesIO(), format="png")
            loaded = sorted(deferred & set(sys.modules))
            assert not loaded, loaded

            from matplotlib_rs import (_api, backend_bases, backend_tools, cbook,
                                       colorizer, contour, font_manager, quiver,
                                       ticker, units)
            for module, name, target in [
                    (m, "locale", "locale"), (m, "pprint", "pprint"),
                    (m, "shutil", "shutil"), (m, "subprocess", "subprocess"),
                    (m, "tempfile", "tempfile"), (_api, "difflib", "difflib"),
                    (cbook, "gzip", "gzip"), (cbook, "shlex", "shlex"),
                    (cbook, "subprocess", "subprocess"),
                    (font_manager, "plistlib", "plistlib"),
                    (font_manager, "subprocess", "subprocess"),
                    (backend_bases, "socket", "socket"),
                    (backend_tools, "uuid", "uuid"), (ticker, "locale", "locale"),
                    (colorizer, "ma", "numpy.ma"), (contour, "ma", "numpy.ma"),
                    (quiver, "ma", "numpy.ma"), (units, "ma", "numpy.ma")]:
                assert name in dir(module), (module, name)
                assert getattr(module, name) is importlib.import_module(target)
            for module in (m, _api, cbook, ticker):
                assert not hasattr(module, "no_such_name")
            assert m.parse_version("3.11.2").release == (3, 11, 2)
            assert "parse_version" in dir(m)

            # Importing axes registers the converter of matplotlib.dates.
            converter = units.registry[datetime.date]
            assert converter is units.registry[datetime.datetime]
            assert converter is units.registry[np.datetime64]
            assert "matplotlib_rs.dates" not in sys.modules
            assert type(converter) is m.dates._SwitchableDateConverter
            assert type(converter).__module__ == "matplotlib_rs.dates"
            assert type(pickle.loads(pickle.dumps(converter))) is type(converter)
            assert m.dates.UTC is datetime.timezone.utc
            fig, ax = plt.subplots()
            ax.plot([datetime.date(2024, 1, d) for d in (1, 5, 9)], [1, 2, 3])
            fig.canvas.draw()
            assert isinstance(ax.xaxis.get_major_formatter(), m.dates.AutoDateFormatter)
            with m.rc_context({"date.converter": "concise"}):
                fig, ax = plt.subplots()
                ax.plot(np.array(["2024-01-01", "2024-03-01"], dtype="datetime64[D]"),
                        [1, 2])
                fig.canvas.draw()
            assert isinstance(ax.xaxis.get_major_formatter(),
                              m.dates.ConciseDateFormatter)
        """, font_cache=True)

    def test_config_and_backend_selection(self):
        self.run_fresh("""
            import os
            import sys
            import matplotlib_rs as m
            import matplotlib_rs.pyplot as plt
            os.environ["MPLBACKEND"] = "svg"
            assert plt.get_backend() == "Agg"
            assert "numpy" not in sys.modules
            assert m.rcParams["backend"] == "Agg"
            assert m.rcParams["lines.linewidth"] == 7.5
            with m.rc_context({"lines.linewidth": 4}):
                assert plt.rcParams["lines.linewidth"] == 4
            assert plt.rcParams["lines.linewidth"] == 7.5
            assert m.get_backend() == "Agg"
        """, config="lines.linewidth: 7.5\nbackend: pdf\n")
        self.run_fresh("""
            import matplotlib_rs as m
            assert m.get_backend(auto_select=False) == "svg"
            m.use("Agg")
            assert m.get_backend() == "Agg"
        """, backend=None, config="backend: svg\n")

    def test_initial_config_before_chdir(self):
        self.run_fresh("""
            import os
            from pathlib import Path
            import matplotlib_rs as m
            Path("other").mkdir()
            os.chdir("other")
            Path("matplotlibrc").write_text("lines.linewidth: 9.5\\n")
            assert m.rcParams["lines.linewidth"] == 7.5
            assert m.rc_params()["lines.linewidth"] == 9.5
        """, config="lines.linewidth: 7.5\n")

    def test_switch_and_invalid_backend(self):
        self.run_fresh("""
            import matplotlib_rs as m
            m.install()
            import matplotlib.pyplot as plt
            m.use("agg")
            assert m.get_backend() == "agg"
            m.use("svg")
            assert plt.get_backend().lower() == "svg"
            plt.switch_backend("agg")
            assert m.get_backend().lower() == "agg"
            try:
                m.use("not_a_backend")
            except ValueError:
                pass
            else:
                raise AssertionError("invalid backend accepted")
        """)

    def test_direct_submodule_imports(self):
        for name in ("cm", "rcsetup", "colors", "figure", "axes"):
            with self.subTest(name=name):
                self.run_fresh(f"""
                    import matplotlib_rs.{name}
                    import matplotlib_rs as m
                    assert m.rcsetup.defaultParams is m.defaultParams
                    assert m.cm._colormaps is m.colormaps
                    assert m.colors.to_rgba("red") == (1., 0., 0., 1.)
                    assert m.cbook is not None and m._mplrs is not None
                    from matplotlib_rs.pyplot import subplots, close
                    fig, _ = subplots()
                    close(fig)
                """)

    def test_star_import_pickling_and_live_globals(self):
        self.run_fresh("""
            import pickle
            import matplotlib_rs as m
            import matplotlib_rs.pyplot as plt
            from matplotlib_rs import *
            from matplotlib_rs.pyplot import *
            assert RcParams is m.RcParams
            assert pickle.loads(pickle.dumps(RcParams)) is RcParams
            assert pickle.loads(pickle.dumps(m.__version_info__)) == m.__version_info__
            assert subplots is plt.subplots and "figure" in dir(plt)
            assert subplots.__module__ == "matplotlib_rs.pyplot"
            calls = []
            orig = plt.figure
            def wrapper(*args, **kwargs):
                calls.append(True)
                return orig(*args, **kwargs)
            plt.figure = wrapper
            fig, ax = subplots()
            assert calls and ax.figure is fig
            close(fig)
        """)

    def test_retry_after_dependency_failure(self):
        self.run_fresh("""
            import sys
            import matplotlib_rs as m
            import matplotlib_rs.pyplot as plt
            sys.modules["numpy"] = None
            for obj, name in [(m, "rcParams"), (plt, "figure")]:
                try:
                    getattr(obj, name)
                except ImportError:
                    pass
                else:
                    raise AssertionError("expected import failure")
            del sys.modules["numpy"]
            assert m.rcParams is plt.rcParams
            fig = plt.figure()
            plt.close(fig)
        """)

    def test_concurrent_first_access(self):
        self.run_fresh("""
            from concurrent.futures import ThreadPoolExecutor
            from threading import Barrier
            import matplotlib_rs as m
            import matplotlib_rs.pyplot as plt
            barrier = Barrier(8)
            def first(i):
                barrier.wait()
                return m.rcParams if i % 2 else plt.rcParams
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(first, range(8)))
            assert all(item is m.rcParams for item in results)
            assert m.get_backend() == plt.get_backend() == "Agg"
        """)

    def test_concurrent_submodule_and_pyplot_import(self):
        # artist reads rcParams while axes is imported. Holding a single
        # lock across both imports can deadlock the two threads.
        self.run_fresh("""
            from concurrent.futures import ThreadPoolExecutor
            from threading import Barrier
            import matplotlib_rs.pyplot as plt
            sync = Barrier(2)
            def load(i):
                sync.wait()
                if i == 0:
                    from matplotlib_rs.axes import Axes
                    return Axes
                return plt.Axes
            with ThreadPoolExecutor(2) as pool:
                a, b = pool.map(load, (0, 1))
            assert a is b
        """)

    def test_concurrent_install(self):
        self.run_fresh("""
            import sys
            from concurrent.futures import ThreadPoolExecutor
            from threading import Barrier
            import matplotlib_rs as m
            initial = list(sys.meta_path)
            barrier = Barrier(16)
            def install(i):
                barrier.wait()
                m.install()
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(install, range(16)))
            import matplotlib.pyplot as plt
            import matplotlib_rs.pyplot as direct
            assert plt is direct
            m.uninstall()
            assert initial == sys.meta_path
        """)

    def test_install_uninstall_idempotent(self):
        self.run_fresh("""
            import sys
            import matplotlib_rs as m
            import matplotlib_rs.pyplot as direct
            initial = list(sys.meta_path)
            for _ in range(100):
                m.install()
                m.install()
                import matplotlib.pyplot as plt
                assert plt is direct
                m.uninstall()
                assert initial == sys.meta_path
                assert "matplotlib" not in sys.modules
                assert "matplotlib.pyplot" not in sys.modules
            assert "numpy" not in sys.modules
        """)


    @unittest.skipIf(importlib.util.find_spec("PIL") is None, "Pillow is not installed")
    def test_pillow_modules_as_after_import_matplotlib(self):
        # `import matplotlib` imports PIL.Image and PIL.PngImagePlugin, so
        # scripts can read them from PIL after only `import PIL`.
        # matplotlib_rs imports them on the first such read.
        self.run_fresh("""
            import sys, threading
            import matplotlib_rs as m
            m.install()
            import matplotlib.pyplot as plt
            plt.figure().savefig(__import__("io").BytesIO())
            import PIL
            assert not any(k.startswith("PIL.") for k in sys.modules if k != "PIL._version")
            assert type(PIL.__loader__).__name__ == "SourceFileLoader"
            assert PIL.__spec__.loader is PIL.__loader__
            errors = []
            def read():
                try:
                    PIL.Image.new("L", (1, 1))
                except Exception as e:
                    errors.append(e)
            threads = [threading.Thread(target=read) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, errors
            assert PIL.PngImagePlugin.PngInfo and PIL.features.check
            assert "__getattr__" not in vars(PIL)
            try:
                PIL.missing
            except AttributeError as e:
                assert str(e) == "module 'PIL' has no attribute 'missing'"
            else:
                raise AssertionError("PIL.missing")
        """)
        for code in ("import PIL.Image", "from PIL import Image", "import PIL.PngImagePlugin"):
            self.run_fresh(f"""
                import matplotlib_rs as m
                m.install()
                {code}
                import PIL
                assert PIL.Image.open and PIL.PngImagePlugin.PngImageFile
            """)
        self.run_fresh("""
            import PIL
            import matplotlib_rs as m
            m.install()
            assert PIL.Image.open
        """)
        self.run_fresh("""
            import matplotlib_rs as m
            m.install()
            import PIL
            m.uninstall()
            assert not hasattr(PIL, "Image")
        """)


if __name__ == "__main__":
    unittest.main()
