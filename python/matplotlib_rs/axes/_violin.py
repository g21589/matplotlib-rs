"""Create the bodies of a violin plot from validated style prototypes.

`Axes.violin` fills each body with ``fill_betweenx`` (or ``fill_between``):
its data goes through unit handling and ``masked_invalid``, a
`.FillBetweenPolyCollection` is created with its colors, line styles and
colorizer, and `add_collection` updates the data limits.  For many violins
this dominates the time after the statistics.

The bodies differ by their data, and by their face color when several are
cycled.  Here one collection per face color is created by the ordinary
constructor; its attribute dict is copied once per body, with its own copies
of the mutable values (arrays, lists, colorizer and callback registries), and
the body's polygon and bounding box are computed by the collection's own
`_make_verts` and `set_verts` from the plain arrays (finite float arrays:
``masked_invalid`` masks nothing and the unit conversion returns them).  The
data limits receive the points `_update_collection_limits` gives for each
body at once (min/max and minpos do not depend on the order).  The returned
objects are ordinary, independently mutable collections.
"""
import functools
import weakref

import numpy as np

from .. import cbook, collections as mcoll, colorizer as mcolorizer
from ._base_rs import _RsChildren, _rs_native, _rs_py_drawn, _rs_switch_child

# Below this many bodies the ordinary loop is used.
MIN_BODIES = 8

_STAT_KEYS = ("mean", "min", "max", "median")

# The values of a collection's dict that each body has its own copy of.
_COPIED = frozenset({
    "_antialiaseds", "_edgecolors", "_facecolors", "_linestyles", "_linewidths",
    "_original_facecolor", "_sizes", "_transforms", "_urls", "_us_linestyles",
    "_us_lw"})
# Mutable values that bodies created by the loop share.
_SHARED = frozenset({"_path_effects", "_sticky_edges"})


def _plain(a):
    return (type(a) is np.ndarray and a.dtype == np.float64 and a.ndim == 1
            and np.isfinite(a).all())


def _copied(value):
    """A copy of a mutable value of a collection's attribute dict."""
    if type(value) is np.ndarray:
        return value.copy()
    if type(value) is list:
        return list(value)
    return value


def _limits_from_data(ax, collection):
    """
    Whether the data limits of *collection* come from its data alone, and
    nothing but the final view limits can be seen: `add_collection` brings
    the view up to date before adding each body's limits, and here this is
    done once, before the last body's (the earlier views are replaced).
    """
    # (get_datalim goes through transData - transData, the identity)
    if (type(collection).get_datalim is not mcoll.FillBetweenPolyCollection.get_datalim
            or collection.get_transform() is not ax.transData):
        return False
    # (no one is told of the intermediate view limits)
    listeners = ax.callbacks.callbacks
    return not any(listeners.get(f"{name}lim_changed")
                   or len(ax._shared_axes[name].get_siblings(ax)) > 1
                   for name in ax._axis_names)


@cbook._gc_paused
def bodies(ax, orientation, side, vpstats, positions, widths, facecolors,
           edgecolor, alpha):
    """
    The bodies of ``ax.violin``, created and added to *ax* as its loop over
    ``zip(vpstats, positions, widths, facecolors)`` does with
    ``side='both'``, or None (with nothing done) when the loop must be used.
    """
    from ._axes import Axes
    n = len(vpstats)
    if (n < MIN_BODIES or side != "both" or edgecolor is not None
            or type(ax) is not Axes or not isinstance(ax._children, _RsChildren)
            or _rs_py_drawn(ax)
            or any(axis.have_units() for axis in ax._axis_map.values())):
        return None
    fill_name = "fill_betweenx" if orientation == "vertical" else "fill_between"
    for name in (fill_name, "_fill_between_x_or_y", "_fill_between_process_units",
                 "_process_unit_info", "add_collection", "_update_collection_limits",
                 "update_datalim", "_set_artist_props", "_datalim_ignores_view",
                 "_request_autoscale_view"):
        if name in ax.__dict__:
            return None
    # The data of each body, as the loop computes it.
    data = []
    try:
        with np.errstate(all="ignore"):
            for stats, pos, width, facecolor in zip(vpstats, positions, widths, facecolors):
                vals = np.array(stats['vals'])
                if len(vals) > 0:
                    vals = 0.5 * width * vals / vals.max()
                coords = stats['coords']
                x1, x2 = -vals + pos, vals + pos
                if not (_plain(coords) and _plain(x1) and _plain(x2)
                        and len(coords) == len(x1) == len(x2) > 0):
                    return None
                for key in _STAT_KEYS:
                    stats[key]
                stats.get('quantiles')
                data.append((coords, x1, x2, facecolor))
    except Exception:
        return None  # (the loop raises the same error, or none)
    if len(data) != n:
        return None

    ind_dir = "y" if orientation == "vertical" else "x"
    kwargs = cbook.normalize_kwargs(
        {"facecolor": None, "edgecolor": edgecolor, "alpha": alpha}, mcoll.Collection)
    switch = functools.partial(_rs_switch_child, weakref.ref(ax))
    templates = {}
    try:
        for coords, x1, x2, facecolor in data:
            if id(facecolor) in templates:
                continue
            kwargs["facecolor"] = facecolor
            # (as _fill_between_x_or_y and add_collection prepare it)
            prototype = mcoll.FillBetweenPolyCollection(
                ind_dir, coords, x1, x2, where=None, interpolate=False, step=None, **kwargs)
            ax._set_artist_props(prototype)
            if not _limits_from_data(ax, prototype):
                return None
            if prototype.get_clip_path() is None:
                prototype.set_clip_path(ax.patch)
            prototype._set_in_autoscale(True)
            if (_rs_native(prototype) or prototype.get_mouseover() or prototype.get_label()
                    or prototype._offset_transform is not None
                    or type(prototype._colorizer) is not mcolorizer.Colorizer):
                return None
            d = prototype.__dict__.copy()
            # (without "_callbacks" until something asks for them)
            d.pop("_callbacks", None)
            for key in ("_colorizer", "_id_colorizer", "callbacks",
                        "_paths", "_bbox"):
                del d[key]
            d["_remove_method"] = ax._children.remove
            d["_rs_native_in"] = False
            d["_rs_switch"] = switch
            mutable = [k for k, v in d.items() if type(v) in (np.ndarray, list)
                       and k not in _SHARED]
            if set(mutable) - _COPIED:
                return None
            if d.get("_original_facecolor") is facecolor:
                mutable.remove("_original_facecolor")  # (passed as is)
            templates[id(facecolor)] = (facecolor, d, mutable)
    except Exception:
        return None

    children = ax._children
    rs = ax._rs
    Collection = mcoll.FillBetweenPolyCollection
    new_colorizer = mcolorizer._DefaultColorizer.new
    CallbackRegistry = cbook.CallbackRegistry
    out = []
    points = []
    for coords, x1, x2, facecolor in data:
        _, template, mutable = templates[id(facecolor)]
        c = Collection.__new__(Collection)
        d = template.copy()
        for k in mutable:
            d[k] = _copied(d[k])
        # (as ColorizingArtist.__init__ and _ScalarMappable.__init__)
        d["callbacks"] = CallbackRegistry(signals=["changed"])
        d["_label"] = f"_child{len(children)}"
        c.__dict__ = d
        late = new_colorizer()
        if type(late) is mcolorizer.Colorizer:
            d["_colorizer"] = late
            d["_id_colorizer"] = late.callbacks.connect('changed', c.changed)
        else:
            d["_rs_late_colorizer"] = late
        c.set_verts(c._make_verts(coords, x1, x2, None))
        list.append(children, c)
        rs.add_child_raw(c)
        out.append(c)
        # (as _update_collection_limits)
        datalim = c.get_datalim(ax.transData)
        p = datalim.get_points()
        if not np.isinf(datalim.minpos).all():
            p = np.concatenate([p, [datalim.minpos]])
        c.get_offset_transform()
        points.append(p)
    # The limits of all bodies but the last, the view as add_collection
    # leaves it before the last body's limits, then those.
    xys = np.concatenate(points[:-1])
    zeros = xys == 0
    both = (zeros & np.signbit(xys)).any(axis=0) & (zeros & ~np.signbit(xys)).any(axis=0)
    if np.isfinite(xys).all() and not both.any():
        ax.update_datalim(xys)
    else:
        for p in points[:-1]:
            ax.update_datalim(p)
    ax._request_autoscale_view()
    ax._unstale_viewLim()
    ax.update_datalim(points[-1])
    ax._request_autoscale_view()
    ax.stale = True
    return out
