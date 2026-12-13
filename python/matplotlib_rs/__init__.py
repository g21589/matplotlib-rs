# Vendored from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB), adapted for matplotlib_rs.
"""
An object-oriented plotting library.

A procedural interface is provided by the companion pyplot module,
which may be imported directly, e.g.::

    import matplotlib_rs.pyplot as plt

or using ipython::

    ipython

at your terminal, followed by::

    In [1]: %matplotlib
    In [2]: import matplotlib.pyplot as plt

at the ipython shell prompt.

For the most part, direct use of the explicit object-oriented library is
encouraged when programming; the implicit pyplot interface is primarily for
working interactively. The exceptions to this suggestion are the pyplot
functions `.pyplot.figure`, `.pyplot.subplot`, `.pyplot.subplots`, and
`.pyplot.savefig`, which can greatly simplify scripting.  See
:ref:`api_interfaces` for an explanation of the tradeoffs between the implicit
and explicit interfaces.

Modules include:

:mod:`matplotlib.axes`
    The `~.axes.Axes` class.  Most pyplot functions are wrappers for
    `~.axes.Axes` methods.  The axes module is the highest level of OO
    access to the library.

:mod:`matplotlib.figure`
    The `.Figure` class.

:mod:`matplotlib.artist`
    The `.Artist` base class for all classes that draw things.

:mod:`matplotlib.lines`
    The `.Line2D` class for drawing lines and markers.

:mod:`matplotlib.patches`
    Classes for drawing polygons.

:mod:`matplotlib.text`
    The `.Text` and `.Annotation` classes.

:mod:`matplotlib.image`
    The `.AxesImage` and `.FigureImage` classes.

:mod:`matplotlib.collections`
    Classes for efficient drawing of groups of lines or polygons.

:mod:`matplotlib.colors`
    Color specifications and making colormaps.

:mod:`matplotlib.cm`
    Colormaps, and the `.ScalarMappable` mixin class for providing color
    mapping functionality to other classes.

:mod:`matplotlib.ticker`
    Calculation of tick mark locations and formatting of tick labels.

:mod:`matplotlib.backends`
    A subpackage with modules for various GUI libraries and output formats.

The base matplotlib namespace includes:

`~matplotlib.rcParams`
    Default configuration settings; their defaults may be overridden using
    a :file:`matplotlibrc` file.

`~matplotlib.use`
    Setting the Matplotlib backend.  This should be called before any
    figure is created, because it is not possible to switch between
    different GUI backends after that.

The following environment variables can be used to customize the behavior:

:envvar:`MPLBACKEND`
    This optional variable can be set to choose the Matplotlib backend. See
    :ref:`what-is-a-backend`.

:envvar:`MPLCONFIGDIR`
    This is the directory used to store user customizations to
    Matplotlib, as well as some caches to improve performance. If
    :envvar:`MPLCONFIGDIR` is not defined, :file:`{HOME}/.config/matplotlib`
    and :file:`{HOME}/.cache/matplotlib` are used on Linux, and
    :file:`{HOME}/.matplotlib` on other platforms, if they are
    writable. Otherwise, the Python standard library's `tempfile.gettempdir`
    is used to find a base directory in which the :file:`matplotlib`
    subdirectory is created.

Matplotlib was initially written by John D. Hunter (1968-2012) and is now
developed and maintained by a host of others.

Occasionally the internal documentation (python docstrings) will refer
to MATLAB®, a registered trademark of The MathWorks, Inc.

"""

__all__ = [
    "__bibtex__",
    "__version__",
    "__version_info__",
    "set_loglevel",
    "ExecutableNotFoundError",
    "get_configdir",
    "get_cachedir",
    "get_data_path",
    "matplotlib_fname",
    "MatplotlibDeprecationWarning",
    "RcParams",
    "rc_params",
    "rc_params_from_file",
    "rcParamsDefault",
    "rcParams",
    "rcParamsOrig",
    "defaultParams",
    "rc",
    "rcdefaults",
    "rc_file_defaults",
    "rc_file",
    "rc_context",
    "use",
    "get_backend",
    "interactive",
    "is_interactive",
    "colormaps",
    "multivar_colormaps",
    "bivar_colormaps",
    "color_sequences",
]


# Initialize the Rust extension at import time. NumPy and the plotting
# configuration are needed only once a user requests plotting functionality.
import os as _os

from . import _mplrs
from ._hook import install, uninstall
from ._deferred import DeferredModule as _DeferredModule

__bibtex__ = r"""@Article{Hunter:2007,
  Author    = {Hunter, J. D.},
  Title     = {Matplotlib: A 2D graphics environment},
  Journal   = {Computing in Science \& Engineering},
  Volume    = {9},
  Number    = {3},
  Pages     = {90--95},
  abstract  = {Matplotlib is a 2D graphics package used for Python
  for application development, interactive scripting, and
  publication-quality image generation across user
  interfaces and operating systems.},
  publisher = {IEEE COMPUTER SOC},
  year      = 2007
}"""


def _get_version():
    """Return the version string used for __version__."""
    return "3.11.2"


__version__ = _get_version()

_package_impl = _DeferredModule("matplotlib_rs._runtime", globals())
_backend_at_import = _os.environ.get("MPLBACKEND")
_requested_backend = None
# Built-in file backends are valid without probing entry points or GUIs.
_FILE_BACKENDS = {"agg", "pdf", "pgf", "ps", "svg", "template"}


def _local_rc_file():
    """Check the two rc locations that may be relative to the working directory."""
    candidates = ["matplotlibrc"]
    override = _os.environ.get("MATPLOTLIBRC")
    if override:
        candidates.extend((override, _os.path.join(override, "matplotlibrc")))
    for path in candidates:
        if _os.path.exists(path) and not _os.path.isdir(path):
            return path
    return None


# Preserve the initial config search when a program changes directory
# between importing the package and using its first plotting command.
_initial_rc_file = _local_rc_file()
if _initial_rc_file:
    _initial_rc_file = _os.path.abspath(_initial_rc_file)
_initial_configdir = _os.environ.get("MPLCONFIGDIR")
if _initial_configdir:
    _initial_configdir = _os.path.abspath(_initial_configdir)


def get_data_path():
    """Return the path to Matplotlib data."""
    return _os.path.join(_os.path.dirname(__file__), "mpl-data")


def use(backend, *, force=True):
    """
    Select the backend used for rendering and GUI integration.

    If pyplot is already imported, `~matplotlib.pyplot.switch_backend` is used
    to switch the backend.

    Parameters
    ----------
    backend : str
        The backend to switch to.  This can either be one of the standard
        backend names, which are case-insensitive:

        - interactive backends:
          GTK3Agg, GTK3Cairo, GTK4Agg, GTK4Cairo, MacOSX, nbAgg, notebook, QtAgg,
          QtCairo, TkAgg, TkCairo, WebAgg, WX, WXAgg, WXCairo, Qt5Agg, Qt5Cairo

        - non-interactive backends:
          agg, cairo, pdf, pgf, ps, svg, template

        or a string of the form: ``module://my.module.name``.

        notebook is a synonym for nbAgg.

        Switching to an interactive backend is not possible if an unrelated
        event loop has already been started (e.g., switching to GTK3Agg if a
        TkAgg window has already been opened).  Switching to a non-interactive
        backend is always possible.

    force : bool, default: True
        If True (the default), raise an `ImportError` if the backend cannot be
        set up (either because it fails to import, or because an incompatible
        GUI interactive framework is already running); if False, silently
        ignore the failure.

    See Also
    --------
    :ref:`backends`
    matplotlib.get_backend
    matplotlib.pyplot.switch_backend

    """
    global _requested_backend
    if isinstance(backend, str) and backend.lower() in _FILE_BACKENDS:
        with _package_impl.lock:
            if not _package_impl.started:
                _requested_backend = backend
                return
    _package_impl.load()
    return _use(backend, force=force)


def get_backend(*, auto_select=True):
    """
    Return the name of the current backend.

    Parameters
    ----------
    auto_select : bool, default: True
        Whether to trigger backend resolution if no backend has been
        selected so far. If True, this ensures that a valid backend
        is returned. If False, this returns None if no backend has been
        selected so far.

        .. versionadded:: 3.10

        .. admonition:: Provisional

           The *auto_select* flag is provisional. It may be changed or removed
           without prior warning.

    See Also
    --------
    matplotlib.use
    """
    with _package_impl.lock:
        if not _package_impl.started:
            name = _requested_backend or _backend_at_import
            if name and name.lower() in _FILE_BACKENDS:
                return name
    _package_impl.load()
    return _get_backend(auto_select=auto_select)


# These modules were previously exposed as a side effect of loading rcParams.
_SUBMODULES = {
    "_api", "_cm", "_cm_bivar", "_cm_listed", "_cm_multivar", "_color_data",
    "_colormap", "_docstring", "_enums", "_fontconfig_pattern",
    "_path", "_rcpush", "backends", "bezier", "cbook", "cm", "colors", "path",
    "rcsetup", "scale", "ticker", "transforms",
    # PR #9: subsystems no longer imported as a side effect of loading
    # pyplot/axes; attribute access imports them on demand (without
    # starting the deferred runtime), as with a direct submodule import.
    "category", "colorbar", "contour", "dates", "inset", "mlab", "quiver",
    "stackplot", "streamplot", "table", "tri", "widgets",
    # PR #11
    "backend_tools", "image",
    # Submodules Matplotlib exposes as package attributes once pyplot
    # (or the runtime) has been imported -- mpl.style, mpl.font_manager
    # and friends.  They are no longer imported as a side effect, so
    # resolve them on attribute access instead of raising AttributeError.
    "artist", "axes", "axis", "collections", "container", "dviread",
    "figure", "font_manager", "ft2font", "gridspec", "legend", "lines",
    "mathtext", "offsetbox", "patches", "projections", "style",
    "texmanager", "text", "units",
}

# PR #11: stdlib names that used to leak into the namespace via top-level
# imports in the runtime; resolve them on attribute access instead.
_LAZY_STDLIB = {
    "Path": ("pathlib", "Path"),
    "locale": ("locale", None),
    "pprint": ("pprint", None),
    "shutil": ("shutil", None),
    "subprocess": ("subprocess", None),
    "tempfile": ("tempfile", None),
    "logging": ("logging", None),
}


def __getattr__(name):
    if name in {"_VersionInfo", "__version_info__"}:
        with _package_impl.lock:
            if "_VersionInfo" not in globals():
                from collections import namedtuple
                version = namedtuple("_VersionInfo", "major minor micro releaselevel serial")
                globals()["_VersionInfo"] = version
                globals()["__version_info__"] = version(
                    *map(int, __version__.split(".")), "final", 0)
            return globals()[name]
    if name in _SUBMODULES:
        from importlib import import_module
        return import_module("." + name, __name__)
    if name in _LAZY_STDLIB:
        from importlib import import_module
        module, attr = _LAZY_STDLIB[name]
        mod = import_module(module)
        return getattr(mod, attr) if attr else mod
    # A 'from . import submodule' probe must not recursively start the
    # runtime while cbook, colors or rcsetup is being imported directly.
    if name in {"colormaps", "multivar_colormaps", "bivar_colormaps"}:
        _package_impl.load()
        from . import cm
        value = getattr(cm, "_" + name)
        globals()[name] = value
        return value
    if name in __all__ or name in {
        "_add_data_doc", "_check_versions", "_dot_uses_fma", "_ensure_handler",
        "_get_config_or_cache_dir", "_get_ssl_context", "_init_tests",
        "_rs_mathtext_layout", "_rs_scale_transform", "_rs_scale_transforms",
        "_rs_py_scale_transforms", "cycler", "sanitize_sequence", "validate_backend",
        "_get_executable_info", "_get_xdg_cache_dir", "_get_xdg_config_dir",
        "_label_from_arg", "_logged_cached", "_open_file_or_url",
        "_parse_to_version_info", "_preprocess_data", "_rc_params_in_file",
        "_replacer", "_rs_register_scale_transform", "_val_or_rc",
    }:
        _package_impl.load()
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__, _SUBMODULES, _LAZY_STDLIB))
