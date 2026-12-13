# Vendored from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB), adapted for matplotlib_rs.
"""
`matplotlib.pyplot` is a state-based interface to matplotlib. It provides
an implicit,  MATLAB-like, way of plotting.  It also opens figures on your
screen, and acts as the figure GUI manager.

pyplot is mainly intended for interactive plots and simple cases of
programmatic plot generation::

    import numpy as np
    import matplotlib_rs.pyplot as plt

    x = np.arange(0, 5, 0.1)
    y = np.sin(x)
    plt.plot(x, y)
    plt.show()

The explicit object-oriented API is recommended for complex plots, though
pyplot is still usually used to create the figure and often the Axes in the
figure. See `.pyplot.figure`, `.pyplot.subplots`, and
`.pyplot.subplot_mosaic` to create figures, and
:doc:`Axes API </api/axes_api>` for the plotting methods on an Axes::

    import numpy as np
    import matplotlib_rs.pyplot as plt

    x = np.arange(0, 5, 0.1)
    y = np.sin(x)
    fig, ax = plt.subplots()
    ax.plot(x, y)
    plt.show()


See :ref:`api_interfaces` for an explanation of the tradeoffs between the
implicit and explicit interfaces.
"""

from . import _package_impl, get_backend
from ._deferred import DeferredModule as _DeferredModule

_pyplot_impl = _DeferredModule("matplotlib_rs._pyplot", globals())


def get_fignums() -> list[int]:
    """Return a list of existing figure numbers."""
    from . import _pylab_helpers
    return sorted(_pylab_helpers.Gcf.figs)


def _load():
    # Other modules (e.g. artist) request rcParams during import. Initialize
    # those settings before acquiring pyplot's lock or importing their code.
    _package_impl.load()
    _pyplot_impl.load()


def __getattr__(name):
    # Import machinery checks for package metadata even on plain modules.
    if not name.startswith("__") or name == "__all__":
        _load()
        if name in globals():
            return globals()[name]
        # The implementation may define its own lazy __getattr__ (e.g.
        # for plt.style / plt.Button, PR #9/#13); delegate to it for
        # names it resolves on demand rather than at load time.
        impl_getattr = globals().get("__getattr__")
        if impl_getattr is not None and impl_getattr is not _stub_getattr:
            return impl_getattr(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_stub_getattr = __getattr__


def __dir__():
    _load()
    return sorted(globals())
