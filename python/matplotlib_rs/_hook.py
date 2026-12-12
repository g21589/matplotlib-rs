"""Import hook making ``import matplotlib`` resolve to ``matplotlib_rs`` (and
``import mpl_toolkits`` to its vendored copy, ``matplotlib_rs.mpl_toolkits``)."""
from _thread import RLock
import sys

_PREFIX = "matplotlib"
_TARGET = "matplotlib_rs"
# (imported name prefix, replacement)
_ALIASES = (("matplotlib", "matplotlib_rs"), ("mpl_toolkits", "matplotlib_rs.mpl_toolkits"))


class _AliasLoader:
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        from importlib import import_module
        return import_module(self.target)

    def exec_module(self, module):
        pass


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        for prefix, repl in _ALIASES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                tname = repl + fullname[len(prefix):]
                break
        else:
            return None
        from importlib.util import find_spec, spec_from_loader
        try:
            tspec = find_spec(tname)
        except (ImportError, ValueError):
            tspec = None
        if tspec is None:
            return None
        spec = spec_from_loader(fullname, _AliasLoader(tname),
                                is_package=tspec.submodule_search_locations is not None)
        return spec


class _FallbackFinder(_Finder):
    """Resolves matplotlib's pure-Python dependencies that are not installed
    (consulted last) to the copies vendored in ``matplotlib_rs._vendor``, so
    that scripts written for matplotlib can import them."""

    def find_spec(self, fullname, path=None, target=None):
        for prefix, repl in _FALLBACKS:
            if fullname == prefix or fullname.startswith(prefix + "."):
                tname = repl + fullname[len(prefix):]
                break
        else:
            return None
        from importlib.util import find_spec, spec_from_loader
        tspec = find_spec(tname)
        if tspec is None:
            return None
        return spec_from_loader(
            fullname, _AliasLoader(tname), is_package=tspec.submodule_search_locations is not None)


_FALLBACKS = (("cycler", "matplotlib_rs._vendor.cycler"),
              ("dateutil", "matplotlib_rs._vendor.dateutil"))
_finder = _Finder()
_fallback_finder = _FallbackFinder()
_install_lock = RLock()


def install():
    """Make ``import matplotlib`` (and submodules) use matplotlib_rs."""
    # Bind the lightweight pyplot alias directly, avoiding a second spec
    # lookup and retaining its canonical __spec__. Import before the lock
    # so that a concurrent import cannot deadlock with install().
    from . import pyplot
    with _install_lock:
        if _finder in sys.meta_path:
            return
        for name in list(sys.modules):
            for prefix, _ in _ALIASES:
                if name == prefix or name.startswith(prefix + "."):
                    mod = sys.modules.get(name)
                    if not getattr(mod, "__name__", "").startswith(_TARGET):
                        raise RuntimeError(
                            f"{prefix} was already imported; call matplotlib_rs.install() "
                            f"before importing {prefix}")
        sys.meta_path.insert(0, _finder)
        sys.meta_path.append(_fallback_finder)
        sys.modules[_PREFIX] = sys.modules[_TARGET]
        sys.modules["matplotlib.pyplot"] = pyplot


def uninstall():
    """Remove the import aliases and both finders registered by install()."""
    with _install_lock:
        if _finder in sys.meta_path:
            sys.meta_path.remove(_finder)
        if _fallback_finder in sys.meta_path:
            sys.meta_path.remove(_fallback_finder)
        for name in list(sys.modules):
            for prefix, _ in _ALIASES:
                if name == prefix or name.startswith(prefix + "."):
                    if getattr(sys.modules.get(name), "__name__", "").startswith(_TARGET):
                        sys.modules.pop(name, None)
