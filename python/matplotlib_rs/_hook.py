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


# The Pillow modules that ``import matplotlib`` imports (matplotlib.colors and
# matplotlib.image) and that saving with the Agg backend adds (PIL.features).
# matplotlib_rs never imports Pillow itself, but scripts written for Matplotlib
# can rely on reading them as attributes of PIL after only ``import PIL``.
_PIL_MODULES = ("PIL.Image", "PIL.PngImagePlugin", "PIL.features")


def _pil_initializing():
    return [name for name, mod in list(sys.modules.items()) if name.startswith("PIL.")
            and getattr(getattr(mod, "__spec__", None), "_initializing", False)]


def _pil_getattr(name):
    """``PIL.<name>`` as after ``import matplotlib``, which imports
    ``PIL.Image`` and ``PIL.PngImagePlugin`` (with what they import).  The
    modules are imported here, on the first such read."""
    from importlib import import_module
    pil = sys.modules.get("PIL")
    missing = AttributeError(f"module 'PIL' has no attribute {name!r}")
    if pil is None or name.startswith("__"):
        raise missing
    # Wait for the Pillow modules that other threads are importing.  While
    # this thread imports one, Pillow reads PIL's attributes before importing
    # its own modules: those reads fail, as without matplotlib_rs.
    while busy := _pil_initializing():
        for mod in busy:
            try:
                import_module(mod)  # returns at once if this thread imports it
            except ImportError:
                pass
            if getattr(getattr(sys.modules.get(mod), "__spec__", None), "_initializing", False):
                raise missing
    for mod in _PIL_MODULES:
        try:
            import_module(mod)
        except ImportError:
            pass
    if pil.__dict__.get("__getattr__") is _pil_getattr:
        pil.__dict__.pop("__getattr__", None)
    try:
        return pil.__dict__[name]
    except KeyError:
        raise missing from None


def _patch_pil(pil):
    if "__getattr__" not in pil.__dict__ and not all(m in sys.modules for m in _PIL_MODULES):
        pil.__getattr__ = _pil_getattr


def _unpatch_pil():
    pil = sys.modules.get("PIL")
    if pil is not None and pil.__dict__.get("__getattr__") is _pil_getattr:
        pil.__dict__.pop("__getattr__", None)


class _PILLoader:
    """Loads PIL with its own loader, then gives it ``_pil_getattr``."""

    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        module.__spec__.loader = module.__loader__ = self._loader
        self._loader.exec_module(module)
        _patch_pil(module)


def _pil_spec(finder, path, target):
    for other in sys.meta_path:
        find = getattr(other, "find_spec", None)
        if other is finder or other is _fallback_finder or find is None:
            continue
        spec = find("PIL", path, target)
        if spec is not None:
            break
    else:
        return None
    if spec.loader is not None and hasattr(spec.loader, "exec_module"):
        spec.loader = _PILLoader(spec.loader)
    return spec


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "PIL":
            return _pil_spec(self, path, target)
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
        if "PIL" in sys.modules:
            _patch_pil(sys.modules["PIL"])


def uninstall():
    """Remove the import aliases and both finders registered by install()."""
    with _install_lock:
        if _finder in sys.meta_path:
            sys.meta_path.remove(_finder)
        if _fallback_finder in sys.meta_path:
            sys.meta_path.remove(_fallback_finder)
        _unpatch_pil()
        for name in list(sys.modules):
            for prefix, _ in _ALIASES:
                if name == prefix or name.startswith(prefix + "."):
                    if getattr(sys.modules.get(name), "__name__", "").startswith(_TARGET):
                        sys.modules.pop(name, None)
