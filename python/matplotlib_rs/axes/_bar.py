"""Create the Rectangles of a bar call from validated style prototypes.

`Axes.bar` creates, styles and adds one Rectangle per bar; each goes through
the constructor, `add_patch` (artist properties, clip path, data limits from
the transformed path) and a full Rust synchronisation.  For thousands of
bars (``hist`` with many bins, long bar charts) this dominates the time.

Bars of the same style differ only by their bounds and sticky edge.  Here one
Rectangle per style is created by the ordinary constructor; its Rust handle is
copied once per bar with the bar's patch transform (`copy_many_rects`) and its
attribute dict is copied with the bar's ``_x0``, ``_y0``, ``_width``,
``_height`` and sticky edges.  The data limits receive the transformed
corners of all bars at once (min/max and minpos do not depend on the order).
The returned objects are ordinary, independently mutable Rectangles.

When the bars differ by no more than their face color, they are not created
at all (unless ``MPLRS_LAZY=0``): the Rust axes draws them from their bounds
as one `_mplrs.ArtistBatch` (see `_base_rs._Pending`), and `bar` returns a
`_PendingBarContainer` whose bars are created, all at once, when the
container (or its ``patches``) is first read, or when ``Axes._children`` is.
The data limits and sticky edges of bars not created yet come from the same
arrays, and so do their boxes for the best place of a legend
(`.Legend._auto_legend_data`); a legend entry of the container copies the
style of a stand-in of the first bar (`_PendingBarContainer._rs_first_bar`).
A bar that is changed (or removed) makes the Rust axes draw the bars from
their own handles, as if they had always existed.
"""
import copyreg
import functools
import os
import weakref

import numpy as np

from .. import _mplrs, artist, cbook, patches
from ..container import BarContainer
from ..path import Path
from ._base_rs import (
    _Pending, _PendingList, _RsChildren, _clipped_by_axes, _rs_native, _rs_py_drawn,
    _rs_switch_child)

# Below this many bars the ordinary loop is used.
MIN_BARS = 32

# Rectangle properties that bar may pass on unchanged to every bar.
_KWARGS = frozenset({
    "alpha", "antialiased", "capstyle", "fill", "gid", "hatch_linewidth",
    "hatchcolor", "in_layout", "joinstyle", "linestyle", "snap", "url",
    "visible", "zorder",
})


def _numeric(a):
    return isinstance(a, np.ndarray) and a.dtype.kind in "iuf"


def _same(values):
    """The common element of the 1D array *values*, or raise ValueError."""
    first = values[0]
    if values.dtype == object:
        if not all(v is first for v in values.tolist()):
            raise ValueError
    elif values.dtype.kind in "iufU":  # (U: hatches)
        if not (values == first).all():
            raise ValueError
    else:
        raise ValueError
    return first


def _scalars(values):
    """``list(values)``: the NumPy scalars the loop over *values* gives (one,
    repeated, if they are all the same: scalars are immutable)."""
    first = values[0]
    same = values == first  # (never for NaN)
    if values.dtype.kind == "f":
        same &= np.signbit(values) == np.signbit(first)  # -0.0 == 0.0
    if same.all():
        return [first] * len(values)
    return list(values)


@cbook._gc_paused
def rectangles(ax, left, bottom, width, height, facecolor, edgecolor,
               linewidth, hatch, patch_labels, kwargs, orientation):
    """
    The Rectangles of ``ax.bar``, created and added to *ax* as its loop over
    ``zip(left, bottom, width, height, facecolor, edgecolor, linewidth,
    hatch, patch_labels)`` does, or None (with nothing done) when the
    ordinary loop must be used.

    *facecolor* is an (n, 4) RGBA array and *edgecolor* None or one, both
    cycled over the bars.
    """
    from ._axes import Axes
    n = len(left)
    if (n < MIN_BARS or type(ax) is not Axes
            or not isinstance(ax._children, _RsChildren) or _rs_py_drawn(ax)
            or any(axis.have_units() for axis in ax._axis_map.values())
            or not kwargs.keys() <= _KWARGS
            or not all(map(_numeric, (left, bottom, width, height)))
            or len(facecolor) == 0 or edgecolor is not None and len(edgecolor) == 0
            or not isinstance(patch_labels, list) or len(patch_labels) != n
            or patch_labels.count("_nolegend_") != n):
        return None
    for name in ("add_patch", "_update_patch_limits", "_set_artist_props",
                 "update_datalim"):
        if getattr(type(ax), name) is not getattr(Axes, name):
            return None
    try:
        lw = _same(linewidth)
        htch = _same(hatch)
    except ValueError:
        return None
    # The bounds as Rectangle._convert_units and Bbox.from_extents give them.
    x0 = left.astype(float)
    y0 = bottom.astype(float)
    x1 = (left + width).astype(float)
    y1 = (bottom + height).astype(float)
    if not (np.isfinite(x0).all() and np.isfinite(y0).all()
            and np.isfinite(x1).all() and np.isfinite(y1).all()):
        return None

    # One prototype per (facecolor, edgecolor) combination of the cycles.
    nf = len(facecolor)
    ne = 1 if edgecolor is None else len(edgecolor)
    index = np.arange(n)
    keys = (index % nf) * ne + index % ne
    styles = np.unique(keys)
    if len(styles) > max(16, n // 8):
        return None  # (almost) one style per bar: nothing to share

    switch = functools.partial(_rs_switch_child, weakref.ref(ax))
    remove = ax._children.remove
    vertical = orientation == "vertical"
    prototypes = {}
    for key in styles.tolist():
        i = int(np.argmax(keys == key))
        r = patches.Rectangle(
            xy=(left[i], bottom[i]), width=width[i], height=height[i],
            facecolor=facecolor[i % nf],
            edgecolor=None if edgecolor is None else edgecolor[i % ne],
            linewidth=lw, label="_nolegend_", hatch=htch)
        r._internal_update(kwargs)
        ax._set_artist_props(r)
        if r.get_clip_path() is None:
            r.set_clip_path(ax.patch)
        r._set_in_autoscale(True)
        if (not _rs_native(r) or r.get_mouseover() or r.angle != 0
                or r.rotation_point != "xy" or r._aspect_ratio_correction != 1):
            return None
        artist._DIRTY.discard(r)
        r._h.set_many(r._rs_props())
        prototypes[key] = r
    Path.unit_rectangle()._interpolation_steps = 100

    sticky_values = bottom if vertical else left
    sticky = sticky_values.astype(float)
    # The data limits: the corners of the patch transform [[x1 - x0, 0, x0],
    # [0, y1 - y0, y0]] applied to the unit rectangle, skipping bars with
    # neither width nor height (as _update_patch_limits does).
    keep = ~((width == 0) & (height == 0))
    corners = None
    if keep.any():
        xa, ya = x0[keep], y0[keep]
        xb = (x1[keep] - xa) + xa
        yb = (y1[keep] - ya) + ya
        corners = np.column_stack([np.concatenate([xa, xb, xb, xa]),
                                   np.concatenate([ya, ya, yb, yb])])

    pending = _pending_bars(ax, prototypes, keys, styles, x0, y0, x1, y1, left, bottom,
                            width, height, sticky_values, sticky, corners, vertical,
                            switch, remove)
    if pending is not None:
        if corners is not None:
            ax.update_datalim(corners)
        return pending
    cols = {"_x0": _scalars(left), "_y0": _scalars(bottom), "_width": _scalars(width),
            "_height": _scalars(height)}
    XYPair = artist._XYPair
    if vertical:
        cols["_sticky_edges"] = [XYPair([], [v]) for v in sticky_values]
    else:
        cols["_sticky_edges"] = [XYPair([v], []) for v in sticky_values]
    names = list(cols)

    out = [None] * n
    for key, r in prototypes.items():
        idx = np.flatnonzero(keys == key) if len(prototypes) > 1 else index
        handles = r._h.copy_many_rects(x0[idx], y0[idx], x1[idx], y1[idx],
                                       1 if vertical else 0, sticky[idx])
        template = r.__dict__.copy()
        template.pop("_callbacks", None)  # (each copy creates its own on first use)
        template["_remove_method"] = remove
        template["_rs_native_in"] = True
        template["_rs_switch"] = switch
        if len(prototypes) == 1:
            columns = [cols[name] for name in names]
        else:
            columns = [[cols[name][i] for i in idx.tolist()] for name in names]
        clones = _mplrs.clone_instances(patches.Rectangle, template, handles, names, columns)
        if len(prototypes) == 1:
            out = clones
        else:
            for i, a in zip(idx.tolist(), clones):
                out[i] = a

    list.extend(ax._children, out)
    ax._rs.add_children_raw([a._h for a in out])
    if corners is not None:
        ax.update_datalim(corners)
    return out


# Attributes of the prototypes of the bars' styles that may differ between
# styles that differ by their face color only (those set below per bar, and
# objects that are equivalent: the clip box and path follow the same Axes
# patch).
_PER_BAR = frozenset({
    "_h", "_callbacks", "_x0", "_y0", "_width", "_height", "_sticky_edges",
    "_original_facecolor", "_facecolor", "clipbox", "_clippath"})


def _face_only(prototypes):
    """Whether the prototypes differ by their face color only."""
    first, *others = prototypes
    d0 = first.__dict__
    for p in others:
        d = p.__dict__
        if d.keys() != d0.keys():
            return False
        for k, v in d.items():
            if k not in _PER_BAR and not artist._rs_same(d0[k], v):
                return False
    return True


def _pending_bars(ax, prototypes, keys, styles, x0, y0, x1, y1, left, bottom, width,
                  height, sticky_values, sticky, corners, vertical, switch, remove):
    """
    The bars of `rectangles` as a `_PendingList` of a `_Pending` drawn by the
    Rust axes as one batch, or None (nothing done) if they are created now:
    ``MPLRS_LAZY=0``, bars of several edge colors or other styles, animated
    bars or bars not clipped by the Axes (which layouts and blitting see; see
    `_clipped_by_axes`).
    """
    if os.environ.get("MPLRS_LAZY", "1") == "0" or patches.Rectangle.__new__ is not object.__new__:
        return None
    protos = [prototypes[k] for k in styles.tolist()]
    proto = protos[0]
    if (any(p.get_animated() or not _clipped_by_axes(p) for p in protos)
            or len(protos) > 1 and not _face_only(protos)):
        return None
    n = len(x0)
    faces = None
    face_cols = None
    if len(protos) > 1:
        which = np.searchsorted(styles, keys)
        faces = np.array([p._facecolor for p in protos], np.float64)[which]
        originals = [p._original_facecolor for p in protos]
        facecolors = [p._facecolor for p in protos]
        face_cols = ([originals[i] for i in which.tolist()],
                     [facecolors[i] for i in which.tolist()])
    children = ax._children
    base = len(children)
    spec = ("rects", proto._h, x0, y0, x1, y1, faces, 1 if vertical else 0, sticky)
    # (the arrays may be the caller's: the bars keep the values given now)
    left, bottom, width, height = left.copy(), bottom.copy(), width.copy(), height.copy()

    def make(handles, switch, dead):
        cols = {"_x0": _scalars(left), "_y0": _scalars(bottom), "_width": _scalars(width),
                "_height": _scalars(height)}
        template = proto.__dict__.copy()
        template.pop("_callbacks", None)  # (each copy creates its own on first use)
        template["_remove_method"] = remove
        template["_rs_native_in"] = True
        template["_rs_switch"] = switch
        if dead:  # (as Axes.clear leaves its children)
            template["_remove_method"] = template["_axes"] = template["_parent_figure"] = None
        names = list(cols)
        columns = [cols[name] for name in names]
        if face_cols is not None:
            names += ["_original_facecolor", "_facecolor"]
            columns += face_cols
        return _mplrs.clone_instances(patches.Rectangle, template, handles, names, columns)

    def first():
        # (what make gives the first bar besides the prototype's attributes)
        own = {"_x0": left[0], "_y0": bottom[0], "_width": width[0], "_height": height[0],
               "_remove_method": remove, "_rs_native_in": True, "_rs_switch": switch}
        if face_cols is not None:
            own["_original_facecolor"] = face_cols[0][0]
            own["_facecolor"] = face_cols[1][0]
        return own

    slot = {"prototype": proto, "make": make, "finite": True, "points": corners,
            "rects": (x0, y0, x1, y1), "first": first}
    pending = _Pending(ax, _mplrs.ArtistBatch(n, base, [spec]), n, [slot])
    pending.set_sticky_columns(0, "y" if vertical else "x", [sticky_values.copy()])
    children._add_pending(pending)
    return _PendingList(pending, [0])


class _PendingBarContainer(BarContainer):
    """
    The `.BarContainer` of a `bar` call whose bars are not created yet (see
    `_pending_bars`): the tuple of the bars of its ``patches`` (a
    `_PendingList`), made when it is first read.  ``len`` does not create the
    bars, nor do the attributes of the container.
    """

    def __new__(cls, patches, *args, **kwargs):
        return tuple.__new__(cls, ())

    def __init__(self, patches, errorbar=None, **kwargs):
        self._rs_bars = patches
        self._rs_items = None
        super().__init__(patches, errorbar, **kwargs)

    def _items(self):
        items = self._rs_items
        if items is None:
            items = self._rs_items = tuple(self._rs_bars)
        return items

    def _rs_first_bar(self):
        """A stand-in in the state of the first bar, while the bars are not
        created (see `_Pending.stand_in`: for the legend, which copies its
        style), or None."""
        if self._rs_items is not None:
            return None
        return self._rs_bars._stand_in()

    def __len__(self):
        if self._rs_items is None:
            return len(self._rs_bars)
        return len(self._rs_items)

    def __iter__(self):
        return iter(self._items())

    def __reversed__(self):
        return reversed(self._items())

    def __getitem__(self, key):
        return self._items()[key]

    def __contains__(self, item):
        return item in self._items()

    def index(self, *args):
        return self._items().index(*args)

    def count(self, value):
        return self._items().count(value)

    def __hash__(self):
        return hash(self._items())

    def __add__(self, other):
        return self._items() + _plain(other)

    def __radd__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return _plain(other) + self._items()

    def __mul__(self, n):
        return self._items() * n

    __rmul__ = __mul__

    def __getnewargs__(self):
        return (self._items(),)

    def __reduce_ex__(self, protocol):
        # (an ordinary BarContainer of the created bars)
        state = self.__dict__.copy()
        del state["_rs_bars"], state["_rs_items"]
        if type(state.get("patches")) is _PendingList:
            state["patches"] = list(state["patches"])
        return copyreg._reconstructor, (BarContainer, tuple, self._items()), state

    def __copy__(self):
        func, args, state = self.__reduce_ex__(4)
        new = func(*args)
        new.__dict__.update(state)
        return new


def _plain(t):
    return t._items() if isinstance(t, _PendingBarContainer) else t


for _name in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
    def _compare(self, other, _op=getattr(tuple, _name)):
        if not isinstance(other, tuple):
            return NotImplemented
        return _op(self._items(), _plain(other))
    _compare.__name__ = _name
    setattr(_PendingBarContainer, _name, _compare)
del _name, _compare
# (as printed and pickled: an ordinary BarContainer)
_PendingBarContainer.__name__ = _PendingBarContainer.__qualname__ = "BarContainer"


def container(patches, errorbar, **kwargs):
    """The BarContainer of `Axes.bar` for the bars *patches*."""
    if type(patches) is _PendingList and patches._pending is not None:
        return _PendingBarContainer(patches, errorbar, **kwargs)
    return BarContainer(patches, errorbar, **kwargs)


def clear_sticky(bars):
    """``patch.sticky_edges.x[:] = patch.sticky_edges.y[:] = []`` for the bars
    of the BarContainer *bars* not created yet; False (nothing done) if they
    were created."""
    if not isinstance(bars, _PendingBarContainer) or bars._rs_items is not None:
        return False
    return bars._rs_bars._clear_sticky()


def style_unchanged(bars, kwargs, label):
    """
    What ``hist`` does to the bars of *bars* (a BarContainer) with its style
    *kwargs* and *label* when the bars are not created yet and *kwargs* is
    empty: ``bars[0].set_label(label)`` if *label* is not None (the other
    bars keep their label '_nolegend_').  False (nothing done) otherwise.
    """
    if (kwargs or not isinstance(bars, _PendingBarContainer)
            or bars._rs_items is not None or bars._rs_bars._pending is None):
        return False
    if label is not None:
        return bars._rs_bars._set_labels([label])
    return True
