# Vendored from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB), adapted for matplotlib_rs.

import re as _re

from . import _api


_cleandoc_cache = {}


_CLEAN_RE = _re.compile(r"\n[^ \n]")
# For the common docstring indents (method/class bodies): a line that
# breaks the margin, a whitespace-only line shorter than the margin
# (whose cleandoc slicing differs from a plain replace), and a line
# at exactly the margin (so the margin is not larger than guessed).
_MARGIN_RES = {
    margin: (
        _re.compile(r"\n(?![ ]{%d})(?=[ ]*[^ \n])" % margin),
        _re.compile(r"\n {1,%d}(?:\n|$)" % (margin - 1)),
        _re.compile(r"\n[ ]{%d}[^ \n]" % margin),
    )
    for margin in (8, 4)
}


def _cleandoc(doc):
    """``inspect.cleandoc`` with fast paths for already-clean text and
    the common 4/8-space docstring indents; anything else falls back
    to the exact implementation below.  Hundreds of docstrings are
    cleaned at import, many of them twice (interpd substitution, then
    the pyplot wrapper note / data-doc augmentation on the cleaned
    text), so recognizing clean text without a per-line loop matters.
    """
    if (not doc or "\t" in doc or "\r" in doc or "\f" in doc
            or "\v" in doc or not doc.isascii()):
        return _cleandoc_exact(doc)
    if (doc[0] not in " \n" and not doc.endswith("\n")
            and ("\n" not in doc or _CLEAN_RE.search(doc))):
        # Some line after the first has no indent, so the margin is 0
        # and there are no blank head/tail lines to trim: unchanged.
        return doc
    for margin, (breaks, short_blank, exact) in _MARGIN_RES.items():
        if breaks.search(doc) or short_blank.search(doc) \
                or not exact.search(doc):
            continue
        body = doc.replace("\n" + " " * margin, "\n")
        i = body.find("\n")
        if i == -1:
            return body.lstrip()
        body = body[:i].lstrip() + body[i:]
        return body.lstrip("\n").rstrip("\n")
    return _cleandoc_exact(doc)


def _cleandoc_exact(doc):
    """``inspect.cleandoc``, with the same result, about twice as fast.

    Hundreds of docstrings are cleaned at import; the stdlib version
    copies the line list repeatedly (slicing, ``pop(0)``) and always
    expandtabs.  The semantics are identical, including returning None
    for a docstring expandtabs cannot handle.
    """
    try:
        if '\t' in doc:
            doc = doc.expandtabs()
    except UnicodeError:
        return None
    lines = doc.split('\n')
    margin = None
    for line in lines[1:]:
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            if margin is None or indent < margin:
                margin = indent
                if margin == 0:
                    break
    lines[0] = lines[0].lstrip()
    if margin:
        lines[1:] = [line[margin:] for line in lines[1:]]
    start = 0
    while start < len(lines) and not lines[start]:
        start += 1
    end = len(lines)
    while end > start and not lines[end - 1]:
        end -= 1
    return '\n'.join(lines[start:end])


def cached_cleandoc(doc):
    """``inspect.cleandoc`` memoized by docstring.

    The same docstring is cleaned repeatedly at import (interpd
    substitution, data-doc augmentation, pyplot wrapper notes), and
    cleandoc is a per-line Python loop over what are often long texts.
    """
    try:
        return _cleandoc_cache[doc]
    except KeyError:
        result = _cleandoc(doc)
        if len(_cleandoc_cache) > 1024:
            _cleandoc_cache.clear()
        _cleandoc_cache[doc] = result
        return result


def kwarg_doc(text):
    """
    Decorator for defining the kwdoc documentation of artist properties.

    This decorator can be applied to artist property setter methods.
    The given text is stored in a private attribute ``_kwarg_doc`` on
    the method.  It is used to overwrite auto-generated documentation
    in the *kwdoc list* for artists. The kwdoc list is used to document
    ``**kwargs`` when they are properties of an artist. See e.g. the
    ``**kwargs`` section in `.Axes.text`.

    The text should contain the supported types, as well as the default
    value if applicable, e.g.:

        @_docstring.kwarg_doc("bool, default: :rc:`text.usetex`")
        def set_usetex(self, usetex):

    See Also
    --------
    matplotlib.artist.kwdoc

    """
    def decorator(func):
        func._kwarg_doc = text
        return func
    return decorator


class Substitution:
    """
    A decorator that performs %-substitution on an object's docstring.

    This decorator should be robust even if ``obj.__doc__`` is None (for
    example, if -OO was passed to the interpreter).

    Usage: construct a docstring.Substitution with a sequence or dictionary
    suitable for performing substitution; then decorate a suitable function
    with the constructed object, e.g.::

        sub_author_name = Substitution(author='Jason')

        @sub_author_name
        def some_function(x):
            "%(author)s wrote this function"

        # note that some_function.__doc__ is now "Jason wrote this function"

    One can also use positional arguments::

        sub_first_last_names = Substitution('Edgar Allen', 'Poe')

        @sub_first_last_names
        def some_function(x):
            "%s %s wrote the Raven"
    """
    def __init__(self, *args, **kwargs):
        if args and kwargs:
            raise TypeError("Only positional or keyword args are allowed")
        self.params = args or kwargs

    def __call__(self, func):
        if func.__doc__:
            doc = cached_cleandoc(func.__doc__)
            func.__doc__ = doc % self.params if "%" in doc else doc
        return func


class _ArtistKwdocLoader(dict):
    def __missing__(self, key):
        if not key.endswith(":kwdoc"):
            raise KeyError(key)
        name = key[:-len(":kwdoc")]
        from .artist import Artist, kwdoc
        try:
            cls, = (cls for cls in _api.recursive_subclasses(Artist)
                    if cls.__name__ == name)
        except ValueError as e:
            raise KeyError(key) from e
        return self.setdefault(key, kwdoc(cls))


class _ArtistPropertiesSubstitution:
    """
    A class to substitute formatted placeholders in docstrings.

    This is realized in a single instance ``_docstring.interpd``.

    Use `~._ArtistPropertiesSubstition.register` to define placeholders and
    their substitution, e.g. ``_docstring.interpd.register(name="some value")``.

    Use this as a decorator to apply the substitution::

        @_docstring.interpd
        def some_func():
            '''Replace %(name)s.'''

    Decorating a class triggers substitution both on the class docstring and
    on the class' ``__init__`` docstring (which is a commonly required
    pattern for Artist subclasses).

    Substitutions of the form ``%(classname:kwdoc)s`` (ending with the
    literal ":kwdoc" suffix) trigger lookup of an Artist subclass with the
    given *classname*, and are substituted with the `.kwdoc` of that class.
    """

    # Placeholders registered by submodules that are imported lazily
    # (quiver, mlab, contour, colorbar, tri); docstrings using them are
    # completed when the owning submodule registers its placeholder.
    _deferred_keys = frozenset({
        "quiver_doc", "barbs_doc", "Spectral", "Single_Spectrum", "PSD",
        "contour_doc", "contour_set_attributes", "_make_axes_kw_doc",
        "_tricontour_doc", "_colormap_kw_doc", "_secax_docstring"})

    def __init__(self):
        self.params = _ArtistKwdocLoader()
        # obj -> [original docstring, [(target, note_adder), ...]]
        self._pending = {}

    def register(self, **kwargs):
        """
        Register substitutions.

        ``_docstring.interpd.register(name="some value")`` makes "name" available
        as a named parameter that will be replaced by "some value".
        """
        self.params.update(**kwargs)
        for obj, (doc, callbacks) in list(self._pending.items()):
            try:
                filled = doc % self.params
            except KeyError:
                continue
            obj.__doc__ = filled
            for callback in callbacks:
                callback(filled)
            del self._pending[obj]

    def add_doc_target(self, source, callback):
        """
        Call *callback(filled_docstring)* once *source*'s docstring is
        completed.  *source* may be a wrapper (e.g. from
        ``_preprocess_data``) around the pending function.  Return whether
        *source* was pending.
        """
        obj = source
        while obj is not None:
            entry = self._pending.get(obj)
            if entry is not None:
                entry[1].append(callback)
                return True
            obj = getattr(obj, "__wrapped__", None)
        return False

    def __call__(self, obj):
        if obj.__doc__:
            doc = cached_cleandoc(obj.__doc__)
            if "%" not in doc:
                obj.__doc__ = doc
                if isinstance(obj, type) and obj.__init__ != object.__init__:
                    self(obj.__init__)
                return obj
            try:
                obj.__doc__ = doc % self.params
            except KeyError as err:
                if err.args[0] not in self._deferred_keys:
                    raise
                # Leave deferred placeholders in place for now; they are
                # substituted by register() when the owning submodule is
                # imported.  Other placeholders are filled immediately.
                params = self.params

                class _Deferred(dict):
                    def __missing__(self, key):
                        if key in _ArtistPropertiesSubstitution._deferred_keys:
                            return f"%({key})s"
                        return params[key]

                obj.__doc__ = doc % _Deferred()
                self._pending[obj] = [doc, []]
        if isinstance(obj, type) and obj.__init__ != object.__init__:
            self(obj.__init__)
        return obj


def copy(source):
    """Copy a docstring from another source function (if present)."""
    def do_copy(target):
        if source.__doc__:
            target.__doc__ = source.__doc__
        return target
    return do_copy


# Create a decorator that will house the various docstring snippets reused
# throughout Matplotlib.
interpd = _ArtistPropertiesSubstitution()
