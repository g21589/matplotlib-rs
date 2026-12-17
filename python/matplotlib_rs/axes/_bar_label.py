"""Create the labels of ``Axes.bar_label`` from the first one.

`Axes.bar_label` creates one Annotation per bar with `Axes.annotate`: the
Annotation and Text constructors (every visual default, then each keyword
argument), the artist properties of the Axes and the Rust child, for each
label.  For many bars this dominates the time.

The labels of a call differ only by their text, their position (the annotated
point *xy*, the offset *xytext* and, for centered labels, the coordinate
function of their bar) and their alignment: everything else comes from the
same keyword arguments, applied by setters that store the value given (see
`_PROPS`).  Here the first label is created by `Axes.annotate`; its attribute
dict is copied for each other label, with the values bar_label's loop
computes for it, its own font properties (a copy, as each Text has), its own
identity transform and Rust handle.  The returned objects are ordinary,
independently mutable Annotations, added to the Axes in order.
"""
import weakref

from .. import _mplrs, cbook, text as mtext
from ..artist import _rs_has_cycle_colors
from .. import transforms as mtransforms
from ._base_rs import _RsChildren, _rs_py_drawn

# Below this many bars the ordinary loop is used.
MIN_LABELS = 8

# Keyword arguments (as normalized for Text) that may be applied to the
# labels by copy: Text.update gives each label the same value (or, for the
# font properties, an equal copy) whatever its text, position and alignment.
# Those creating an object per label (bbox, clip_on with Axes.annotate's clip
# path, arrowprops) or depending on the label are not here.
_PROPS = frozenset({
    "alpha", "animated", "antialiased", "color", "fontfamily", "fontname",
    "fontproperties", "fontsize", "fontstretch", "fontstyle", "fontvariant",
    "fontweight", "gid", "in_layout", "label", "linespacing", "parse_math",
    "path_effects", "picker", "rasterized", "rotation", "rotation_mode", "snap",
    "url", "usetex", "visible", "wrap", "zorder",
})

# Arguments of Axes.annotate itself (not Text properties) that may be given
# to bar_label: the same for all its labels.
_ANNOTATE_ARGS = frozenset({"xycoords", "annotation_clip"})


def _eligible(ax, kwargs, n):
    """Whether the labels may be copied from the first one."""
    from ._axes import Axes
    if (n < MIN_LABELS or type(ax) is not Axes
            or not isinstance(ax._children, _RsChildren) or _rs_py_drawn(ax)):
        return False
    for name in ("annotate", "_add_text", "_set_artist_props"):
        if name in ax.__dict__:
            return False
    props = {k: v for k, v in kwargs.items() if k not in _ANNOTATE_ARGS}
    try:
        props = cbook.normalize_kwargs(props, mtext.Text)
    except TypeError:
        return False
    return props.keys() <= _PROPS


def _template(ax, a):
    """The attribute dict shared (by copy) by the copies of the label *a*
    (just created by ``ax.annotate``), or None if it must not be copied."""
    if (type(a) is not mtext.Annotation or a.__dict__.get("_rs_native_in") is not False
            or a.arrow_patch is not None or a._bbox_patch is not None
            or a._clippath is not None or a.get_mouseover()
            or not isinstance(a.__dict__.get("_h"), _mplrs.Text)
            or type(a.__dict__.get("_transform")) is not mtransforms.IdentityTransform
            or a._renderer is not None
            or a._remove_method != ax._children.remove
            or _rs_has_cycle_colors(a)):
        return None
    d = a.__dict__.copy()
    d.pop("_callbacks", None)  # (each copy creates its own on first use)
    return d


class Annotator:
    """
    ``annotate(text, xy, xytext, ha, va)`` creates and adds to *ax* the label
    ``ax.annotate(text, xy, xytext, textcoords="offset points", ha=ha, va=va,
    **kwargs)`` gives, with *kwargs* as it is at the call (bar_label sets the
    coordinate function of centered labels there).
    """

    def __init__(self, ax, kwargs, n):
        self._ax = ax
        self._kwargs = kwargs
        self._template = None
        self._copy = _eligible(ax, kwargs, n)

    def __call__(self, text, xy, xytext, ha, va):
        if self._template is None:
            a = self._ax.annotate(text, xy, xytext, textcoords="offset points",
                                  ha=ha, va=va, **self._kwargs)
            if self._copy:
                self._template = _template(self._ax, a)
                self._copy = self._template is not None
            return a
        return self._make(text, xy, xytext, ha, va)

    def _make(self, text, xy, xytext, ha, va):
        # As Annotation(text, xy, xytext=xytext, xycoords=..., ...) and
        # Axes.annotate set what differs between the labels, in this order
        # (the same checks raise the same errors before anything is added).
        x, y = xy
        xycoords = self._kwargs.get("xycoords", "data")
        if (isinstance(xycoords, tuple) and any(map(_is_offset, xycoords))
                or _is_offset(xycoords)):
            raise ValueError("xycoords cannot be an offset coordinate")
        tx, ty = xytext
        s = '' if text is None else str(text)  # (as Text.set_text)
        d = self._template.copy()
        d["xy"] = x, y
        d["_xycoords"] = xycoords
        d["_x"] = tx
        d["_y"] = ty
        d["_text"] = s if s != '' else ''
        d["_horizontalalignment"] = ha
        d["_verticalalignment"] = va
        d["_fontproperties"] = d["_fontproperties"].copy()
        d["_transform"] = mtransforms.IdentityTransform()
        a = mtext.Annotation.__new__(mtext.Annotation)
        h = d["_h"] = _mplrs.Text(0.0, 0.0, "")
        a.__dict__ = d
        h.set_owner(weakref.ref(a))
        # (as Axes._add_text: _RsChildren.append of a label drawn by Python)
        ax = self._ax
        children = ax._children
        list.append(children, a)
        ax._rs.add_child_raw(a)
        d["_remove_method"] = children.remove
        return a


def _is_offset(s):
    return isinstance(s, str) and s.startswith("offset")
