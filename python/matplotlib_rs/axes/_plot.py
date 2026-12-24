"""The lines of a ``plot`` call with many columns, created when they are read.

``ax.plot(Y)`` with a 2D *Y* creates, styles, adds and synchronises one
Line2D per column; for hundreds of columns this dominates the time of the
figure.  The lines differ only by their data and by the entries of the
property cycle they take (their color): line *j* takes entry ``j % L`` of
the cycle (of length *L*) from where it stands.

Here one Line2D per entry is created by plot's own code (`_make_line`) as
the prototype of the lines of that entry, and the Rust axes draws the lines
from the arrays as one `_mplrs.ArtistBatch` (see `_base_rs._Pending`): line
*j* is line ``j // L`` of slot ``j % L``, so that the lines are children of
the Axes in the order of the columns.  The lines of the last, incomplete
turn of the cycle are created at once, as plot creates them.  The data
limits are those of the lines added one after the other
(`_path.lines_data_limits`).

`plot` returns a `_PendingList` that creates the lines when it is first
read; ``Axes._children`` creates them when it is read.  A line that is
changed (or removed) makes the Rust axes draw the lines from their own
handles, as if they had always existed.  The search of the best place of a
legend reads the arrays (see `.Legend._auto_legend_data`).
``MPLRS_LAZY=0`` creates the lines in plot.
"""
import os

import numpy as np

from .. import _mplrs, _path, artist, cbook, lines as mlines
from ..path import Path
from ._base import _AxesBase, _process_plot_format, _process_plot_var_args
from ._base_rs import (
    _Pending, _PendingList, _RsChildren, _clipped_by_axes, _rs_native, _rs_py_drawn)

# Below this many lines the ordinary loop is used.
MIN_LINES = 32

# Lines of more points are created at once: the Rust batch would draw them
# one after the other, where the Agg renderer draws separate lines together
# (see `layer_plans` in src/mpl/batch.rs).
MAX_POINTS = 1000

# Line2D properties that plot may pass on unchanged to every line
# (normalized names).
_KWARGS = frozenset({
    "alpha", "antialiased", "color", "dash_capstyle", "dash_joinstyle",
    "dashes", "fillstyle", "gapcolor", "gid", "in_layout", "label",
    "linestyle", "linewidth", "marker", "markeredgecolor", "markeredgewidth",
    "markerfacecolor", "markerfacecoloralt", "markersize", "snap",
    "solid_capstyle", "solid_joinstyle", "url", "visible", "zorder",
})

# Methods plot relies on, which must not be replaced (on the Axes class or
# instance, or on the processor of plot's arguments).
_METHODS = ("add_line", "_update_line_limits", "_set_artist_props")
_MAKE_LINE = _process_plot_var_args._make_line

_EMPTY = np.empty(0)


def _numeric(a):
    return type(a) is np.ndarray and a.dtype.kind in "iuf" and 1 <= a.ndim <= 2


def _prototype_ok(ax, line):
    """Whether *line* (a prototype added as `add_line` adds lines, but not
    added) may stand for lines drawn by the Rust axes as a batch.  (Lines not
    created yet are clipped by the Axes: layouts create those that may count,
    see `_Pending.make_layout_artists`.)"""
    return (type(line) is mlines.Line2D and _rs_native(line)
            and not line.get_mouseover() and line._picker is None
            and not line.get_animated() and _clipped_by_axes(line)
            and line._drawstyle == "default" and line._markevery is None
            and line.get_transform() is ax.transData)


def _relim_ok(points):
    """Whether the (N, 2) *points* of lines may stand for the lines in
    `~.Axes.relim` (see `_Pending.limit_points`): all finite, and no -0.0
    where a limit is zero (its sign would depend on the order of the
    updates; without -0.0 it does not, nor do other values)."""
    lo, hi = points.min(axis=0), points.max(axis=0)  # (NaN if any is NaN)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        return False
    return not any(np.signbit(col[col == 0]).any()
                   for col in points.T[(lo == 0) | (hi == 0)])


@cbook._gc_paused
def plot(ax, args, data, kwargs):
    """
    ``ax.plot(*args, data=data, **kwargs)`` (with normalized *kwargs*) for
    many lines of one ``([x], y, [fmt])`` group, with the lines added as a
    batch and created when they are read; None (nothing done) if plot must
    create the lines.
    """
    from ._axes import Axes
    if (data is not None or not 1 <= len(args) <= 3
            or os.environ.get("MPLRS_LAZY", "1") == "0"
            or type(ax) is not Axes or not isinstance(ax._children, _RsChildren)
            or _rs_py_drawn(ax) or not kwargs.keys() <= _KWARGS
            or not ax.__dict__.keys().isdisjoint(_METHODS)
            or any(getattr(Axes, name) is not getattr(_AxesBase, name) for name in _METHODS)
            or type(ax._get_lines) is not _process_plot_var_args
            or _process_plot_var_args._make_line is not _MAKE_LINE
            or "_make_line" in ax._get_lines.__dict__
            or ax._get_lines.output != "Line2D"
            or mlines.Line2D.__new__ is not object.__new__
            or any(axis.have_units() for axis in ax._axis_map.values())):
        return None
    # the group: (y,), (y, fmt), (x, y) or (x, y, fmt)
    if isinstance(args[-1], str):
        *xy, fmt = args
    else:
        xy, fmt = list(args), None
    if not 1 <= len(xy) <= 2 or not all(map(_numeric, xy)):
        return None
    y = xy[-1]
    m = y.shape[0]
    x = xy[0] if len(xy) == 2 else np.arange(m, dtype=float)  # (index_of)
    ncx = x.shape[1] if x.ndim == 2 else 1
    ncy = y.shape[1] if y.ndim == 2 else 1
    n = max(ncx, ncy)
    if (x.shape[0] != m or min(ncx, ncy) == 0 or ncx > 1 and ncy > 1 and ncx != ncy
            or n < MIN_LINES or not 1 <= m <= MAX_POINTS):
        return None
    label = kwargs.get("label")
    if not cbook.is_scalar_or_string(label):
        return None  # (one label per line)
    # (as _plot_args: the style of the format string)
    kw = {}
    if fmt is not None:
        try:
            parsed = _process_plot_format(fmt)
        except ValueError:
            return None
        for prop_name, val in zip(("linestyle", "marker", "color"), parsed):
            if val is not None:
                if fmt.lower() != "none" and prop_name in kwargs and val != "None":
                    return None  # (plot warns of the conflict)
                kw[prop_name] = val

    get_lines = ax._get_lines
    cycle = get_lines._prop_cycle
    start = cycle._idx
    for axis, values in ((ax.xaxis, x), (ax.yaxis, y)):
        axis.update_units(values)
        if axis.have_units():
            return None  # (plot then updates the units again, as it would)

    # One prototype per entry of the cycle the lines take (one in all if
    # they take none), made as plot makes lines (an error is plot's, with
    # the cycle advanced as plot advances it); each prototype is the line of
    # its first column.
    prototypes = []
    while True:
        line, _ = get_lines._make_line(ax, _EMPTY, _EMPTY, kw, {**kwargs, "label": label})
        prototypes.append(line)
        if cycle._idx == start or len(prototypes) > n // 2:
            break
    for line in prototypes:  # (as add_line)
        ax._set_artist_props(line)
        if line.get_clip_path() is None:
            line.set_clip_path(ax.patch)
        line._set_in_autoscale(True)
        artist._DIRTY.discard(line)
    nslots = len(prototypes)
    if nslots > n // 2 or not all(_prototype_ok(ax, p) for p in prototypes):
        cycle._idx = start
        return None
    # (the cycle is where it was: the lines of each turn take it all)
    for p in prototypes:
        p._h.set_many(p._rs_props())

    # The data: the original columns (private copies: each line keeps its
    # column as plot gives it) and as recache converts them.
    xo = np.array(x.reshape(m, ncx).T, order="C")  # (ncx, m), of the dtype of x
    yo = np.array(y.reshape(m, ncy).T, order="C")
    xf = xo.astype(float, copy=False)
    yf = yo.astype(float, copy=False)
    rows = n // nslots
    lazy = rows * nslots
    children = ax._children
    base = len(children)
    specs, slots = [], []
    for s, proto in enumerate(prototypes):
        columns = np.arange(s, lazy, nslots)  # (the lines of the slot)
        xs = xf[columns % ncx]
        ys = yf[columns % ncy]
        auto_label = not proto._label
        specs.append(("lines", proto._h, xs, ys, auto_label))
        points = np.column_stack([xs.ravel(), ys.ravel()])
        slots.append({
            "prototype": proto, "points": points, "finite": _relim_ok(points),
            "lines": (points, m),
            "make": _maker(proto, columns, ncx, ncy, xo, yo, auto_label, base, children.remove),
        })
    batch = _mplrs.ArtistBatch(rows, base, specs)

    # the data limits, line after line (as add_line)
    limits = ax.dataLim
    ignore = ax.ignore_existing_data_limits
    if ignore is None:
        ignore = limits._ignore
    found = _path.lines_data_limits(
        limits._points.ravel().tolist(), limits._minpos.tolist(), bool(ignore), xf, yf, lazy)
    if found is None:  # (both signs of zero: NumPy decides, line by line)
        for j in range(lazy):
            limits.update_from_path(Path(np.column_stack([xf[j % ncx], yf[j % ncy]])),
                                    ax.ignore_existing_data_limits)
            ax.ignore_existing_data_limits = False
    else:
        points, minpos, changed = found
        if changed:
            limits.invalidate()
            limits._points[...] = np.reshape(points, (2, 2))
            limits._minpos[...] = minpos
        ax.ignore_existing_data_limits = False

    pending = _Pending(ax, batch, rows, slots)
    children._add_pending(pending)
    ax.stale = True
    # the lines of the last turn of the cycle, as plot creates them
    tail = []
    for j in range(lazy, n):
        line, _ = get_lines._make_line(ax, x.reshape(m, ncx)[:, j % ncx],
                                       y.reshape(m, ncy)[:, j % ncy], kw,
                                       {**kwargs, "label": label})
        tail.append(ax.add_line(line))
    return _PendingList(pending, list(range(nslots)), tail)


def _maker(proto, columns, ncx, ncy, xo, yo, auto_label, base, remove):
    """The ``make`` of the slot of *proto* (see `_Pending`): the lines of the
    columns *columns*, copies of *proto* with their own data (a copy of
    their columns of *xo* and *yo*, as plot's lines have) and labels."""

    def make(handles, switch, dead):
        template = proto.__dict__.copy()
        template.pop("_callbacks", None)  # (each copy creates its own on first use)
        template["_remove_method"] = remove
        template["_rs_native_in"] = True
        template["_rs_switch"] = switch
        if dead:  # (as Axes.clear leaves its children)
            template["_remove_method"] = template["_axes"] = template["_parent_figure"] = None
        js = columns.tolist()
        names = ["_xorig", "_yorig"]
        cols = [[xo[j % ncx].copy() for j in js], [yo[j % ncy].copy() for j in js]]
        if auto_label:
            names.append("_label")
            cols.append([f"_child{base + j}" for j in js])
        return _mplrs.clone_instances(mlines.Line2D, template, handles, names, cols)

    return make
