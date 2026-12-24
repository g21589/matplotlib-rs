"""Create the wedges and labels of a pie chart from validated style prototypes.

`Axes.pie` creates, styles and adds one Wedge per value, and `Axes.pie_label`
one Text per wedge; each goes through its constructor, the Axes' ``add_*``
method (artist properties, clip path, data limits for wedges) and a full Rust
synchronisation.  For pies of many values this dominates the time.

The wedges of a pie share their style; they differ by their center, angles,
face color, hatch and label, and the labels of a `pie_label` call differ by
their position, text, alignment and rotation.  Here one artist of each kind
is created by the ordinary constructor and styled as the loop styles each
one; its attribute dict and Rust handle are copied once per wedge or label,
with the values the loop gives it (computed by the same code).  The data
limits receive the points `_update_patch_limits` evaluates on each wedge
path at once (min/max and minpos do not depend on the order); the extrema of
the arcs are computed only for the few wedges that may have some (see
`_curve_paths_points`).  The returned objects are ordinary, independently
mutable Wedges and Texts.
"""
import functools
import math
import weakref
from numbers import Real

import numpy as np

import matplotlib_rs as mpl
from .. import artist, cbook, colors as mcolors, hatch as mhatch, patches, text as mtext
from .. import transforms as mtransforms
from ._base_rs import _RsChildren, _rs_native, _rs_py_drawn, _rs_switch_child

# Below this many wedges or labels the ordinary loops are used.
MIN_ARTISTS = 8

# Wedge properties that pie may apply to the prototype, as its loop applies
# them to each wedge after its face color, hatch and label: none of them
# depends on these, and those depending on alpha and fill (the face color)
# are computed with the prototype's alpha and fill.
_WEDGE_PROPS = frozenset({
    "alpha", "antialiased", "capstyle", "edgecolor", "fill", "gid", "hatch_linewidth",
    "hatchcolor", "in_layout", "joinstyle", "linestyle", "linewidth", "snap", "url",
    "visible", "width", "zorder",
})

# Text properties that pie_label may apply to the prototype (as its loop
# applies them to each label after its position, text, alignment and
# rotation, none of which they depend on).
_TEXT_PROPS = frozenset({
    "alpha", "antialiased", "color", "fontfamily", "fontname", "fontsize",
    "fontstretch", "fontstyle", "fontvariant", "fontweight", "gid", "in_layout",
    "linespacing", "snap", "url", "visible", "zorder",
})


def _eligible(ax, n):
    """Whether the artists of *ax* may be created here (nothing overridden)."""
    from ._axes import Axes
    if (n < MIN_ARTISTS or type(ax) is not Axes
            or not isinstance(ax._children, _RsChildren) or _rs_py_drawn(ax)
            or any(axis.have_units() for axis in ax._axis_map.values())):
        return False
    for name in ("add_patch", "_update_patch_limits", "_set_artist_props",
                 "update_datalim", "text", "_add_text"):
        if name in ax.__dict__:
            return False
    return True


def _template(ax, prototype):
    """The attribute dict shared (by copy) by the copies of *prototype*."""
    if (not _rs_native(prototype) or prototype.get_mouseover()
            or artist._rs_has_cycle_colors(prototype)):
        return None
    artist._DIRTY.discard(prototype)
    prototype._h.set_many(prototype._rs_props())
    d = prototype.__dict__.copy()
    d.pop("_callbacks", None)  # (each copy creates its own on first use)
    del d["_h"]
    d["_remove_method"] = ax._children.remove
    d["_rs_native_in"] = True
    d["_rs_switch"] = functools.partial(_rs_switch_child, weakref.ref(ax))
    return d


@cbook._gc_paused
def wedges(ax, fracs, labels, explode, center, radius, theta1, counterclock,
           get_next_color, hatch_cycle, wedgeprops):
    """
    The Wedges of ``ax.pie`` without shadows, created and added to *ax* as
    its loop over ``zip(fracs, labels, explode)`` does, or None (with nothing
    done, no color or hatch drawn from the cycles) when the loop must be used.
    """
    if not _eligible(ax, len(fracs)):
        return None
    try:
        props = cbook.normalize_kwargs(wedgeprops, patches.Patch)
    except TypeError:
        return None
    if not props.keys() <= _WEDGE_PROPS:
        return None
    try:
        prototype = patches.Wedge((0, 0), radius, 0, 90, clip_on=False, label="")
        prototype.set(**wedgeprops)
    except Exception:
        return None  # (the loop raises the same error)
    ax._set_artist_props(prototype)
    if prototype.get_clip_path() is None:
        prototype.set_clip_path(ax.patch)
    prototype._set_in_autoscale(True)
    template = _template(ax, prototype)
    if template is None:
        return None
    # As Patch._set_facecolor and get_hatchcolor compute them.
    alpha = prototype._alpha if prototype._fill else 0
    to_rgba = mcolors.to_rgba
    validate_hatch = mhatch._validate_hatch_pattern

    out = []
    paths = []
    rs_props = []
    Wedge = patches.Wedge
    IdentityTransform = mtransforms.IdentityTransform
    try:
        for frac, label, expl in zip(fracs, labels, explode):
            # (as pie's loop)
            x_pos, y_pos = center
            theta2 = (theta1 + frac) if counterclock else (theta1 - frac)
            thetam = 2 * np.pi * 0.5 * (theta1 + theta2)
            x_pos += expl * math.cos(thetam)
            y_pos += expl * math.sin(thetam)
            # (as Wedge(..., facecolor=get_next_color(), hatch=next(hatch_cycle),
            # clip_on=False, label=label) sets them, in this order)
            color = get_next_color()
            hatch = next(hatch_cycle)
            facecolor = to_rgba(mpl._val_or_rc(color, 'patch.facecolor'), alpha)
            validate_hatch(hatch)
            w = Wedge.__new__(Wedge)
            d = template.copy()
            d["_original_facecolor"] = color
            d["_facecolor"] = facecolor
            d["_hatch"] = hatch
            d["_label"] = str(label) if label is not None else None
            d["center"] = (x_pos, y_pos)
            d["theta1"] = 360. * min(theta1, theta2)
            d["theta2"] = 360. * max(theta1, theta2)
            d["_patch_transform"] = IdentityTransform()
            w.__dict__ = d
            w._recompute_path()
            path = w._path
            paths.append((path.vertices.tolist(), path.codes.tolist()))
            p = {"facecolor_rgba": tuple(map(float, facecolor)),
                 "label": "" if w._label is None else w._label,
                 "hatch": hatch, "hatch_np": isinstance(hatch, np.str_)}
            if hatch:
                p["hatchcolor_rgba"] = tuple(map(float, w.get_hatchcolor()))
            rs_props.append(p)
            out.append(w)
            theta1 = theta2
    finally:
        # (on error, the wedges before are added, as by the loop)
        _add(ax, prototype, out, paths, rs_props)
    return out


def _add(ax, prototype, out, paths, rs_props):
    from ..axes._base import _curve_paths_points
    if not out:
        return
    # The points add_patch evaluates on each wedge path (which is well formed:
    # its points raise no error).
    points = _curve_paths_points([w._path for w in out])
    handles = prototype._h.copy_many_with(paths, rs_props)
    for w, h in zip(out, handles):
        w.__dict__["_h"] = h
    list.extend(ax._children, out)
    ax._rs.add_children_raw(handles)
    # The data limits, as add_patch's (the transform from a wedge to data
    # coordinates is the identity).  Bbox.update_from_path takes the min/max
    # of each column: sequential updates give the same bits but for the sign
    # of a zero limit when a column has both zeros.
    xys = np.concatenate(points)
    finite = np.isfinite(xys).all()
    zeros = xys == 0
    both = (zeros & np.signbit(xys)).any(axis=0) & (zeros & ~np.signbit(xys)).any(axis=0)
    if finite and not both.any():
        ax.update_datalim(xys)
    else:
        for pts in points:
            ax.update_datalim(pts)


@cbook._gc_paused
def texts(ax, container, labels, distance, alignment, rotate, textprops):
    """
    The label Texts of ``ax.pie_label``, created and added to *ax* as its
    loop over ``zip(container.wedges, labels)`` does (*alignment* is resolved),
    or None (with nothing done) when the loop must be used.
    """
    wedges = container.wedges
    if not _eligible(ax, len(wedges)) or not all(type(w) is patches.Wedge for w in wedges):
        return None
    try:
        props = cbook.normalize_kwargs(textprops, mtext.Text)
    except TypeError:
        return None
    if not props.keys() <= _TEXT_PROPS:
        return None
    try:
        # (as Axes.text(x, y, label, clip_on=False, rotation=...,
        # horizontalalignment=..., verticalalignment=...) creates them)
        prototype = mtext.Text(0, 0, text='', verticalalignment='center',
                               horizontalalignment='center', transform=ax.transData,
                               clip_on=False)
        if prototype.get_clip_path() is None:
            prototype.set_clip_path(ax.patch)
        ax._set_artist_props(prototype)
        prototype.set(**textprops)
    except Exception:
        return None
    template = _template(ax, prototype)
    if template is None:
        return None
    fontproperties = prototype._fontproperties

    out = []
    owners = []
    rs_props = []
    Text = mtext.Text
    for wedge, label in zip(wedges, labels):
        # (as pie_label's loop)
        thetam = 2 * np.pi * 0.5 * (wedge.theta1 + wedge.theta2) / 360
        xt = wedge.center[0] + distance * wedge.r * math.cos(thetam)
        yt = wedge.center[1] + distance * wedge.r * math.sin(thetam)
        if alignment == 'outer':
            label_alignment_h = 'left' if xt > 0 else 'right'
        else:
            label_alignment_h = 'center'
        label_alignment_v = 'center'
        label_rotation = 'horizontal'
        if rotate:
            if alignment == 'outer':
                label_alignment_v = 'bottom' if yt > 0 else 'top'
            label_rotation = (np.rad2deg(thetam) + (0 if xt > 0 else 180))
        # (as Text.set_rotation)
        if isinstance(label_rotation, Real):
            rotation = float(label_rotation) % 360
        else:
            rotation = 0.
        t = Text.__new__(Text)
        d = template.copy()
        d["_x"] = xt
        d["_y"] = yt
        d["_text"] = '' if label is None else str(label)
        d["_horizontalalignment"] = label_alignment_h
        d["_verticalalignment"] = label_alignment_v
        d["_rotation"] = rotation
        d["_fontproperties"] = fontproperties.copy()
        t.__dict__ = d
        out.append(t)
        owners.append(weakref.ref(t))
        rs_props.append({"x": float(xt), "y": float(yt), "text": d["_text"],
                         "ha": label_alignment_h, "va": label_alignment_v,
                         "rotation": rotation})
    handles = prototype._h.copy_many(owners, rs_props)
    for t, h in zip(out, handles):
        t.__dict__["_h"] = h
    list.extend(ax._children, out)
    ax._rs.add_children_raw(handles)
    ax.stale = True
    return out
