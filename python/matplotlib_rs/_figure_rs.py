"""
The Rust side of `matplotlib.figure.Figure`.

The Python Figure keeps matplotlib's state and logic (size, dpi, layout
engines, axes management, ``savefig``); its Rust twin mirrors the geometry
and draws the figure: the patch, the axes and the figure-level artists.
"""

import functools
import operator
import weakref

from . import _mplrs
from . import artist as martist
from . import patches as mpatches
from . import text as mtext
from . import transforms as mtransforms
from .backend_bases import DrawEvent
from .axes._base_rs import (
    _FlushBbox, _rs_after_draw, _rs_draw_positions, _rs_label_axes, _rs_native,
    _rs_sync_helper_axes, _rs_title_axes)


class _FlushAffine2D(mtransforms.Affine2D):
    """An Affine2D whose changes are mirrored to the Rust model."""

    def __init__(self, owner, matrix=None, **kwargs):
        super().__init__(matrix, **kwargs)
        self._rs_owner_ref = weakref.ref(owner)

    def invalidate(self):
        owner = self._rs_owner_ref()
        if owner is not None:
            martist._DIRTY.add(owner)
        return super().invalidate()


class _FlushBboxTransformTo(mtransforms.BboxTransformTo):
    """``transFigure``: its ``_boxout`` is replaced by ``bbox_inches='tight'``."""

    def __init__(self, boxout, owner, **kwargs):
        super().__init__(boxout, **kwargs)
        self._rs_owner_ref = weakref.ref(owner)
        self._rs_spec = "figure"

    def invalidate(self):
        owner = self._rs_owner_ref()
        if owner is not None:
            martist._DIRTY.add(owner)
        return super().invalidate()


# transforms print (and SVG hashes clip paths by) their class name: keep
# matplotlib's names
_FlushAffine2D.__name__ = "Affine2D"
_FlushBboxTransformTo.__name__ = "BboxTransformTo"


# the category the Rust figure gives to natively drawn artists
_NATIVE_CATEGORY = {"Line2D": 2, "Patch": 3, "Text": 4}


def _rs_fig_native(a, category):
    if not _rs_native(a):
        return False
    return _NATIVE_CATEGORY.get(type(a._h).__name__) == category


def _rs_fig_switch(rootref, category, sfid, a):
    root = rootref()
    native = _rs_fig_native(a, category)
    if root is None or native == a.__dict__.get("_rs_native_in"):
        return
    old = a._h if a._rs_native_in else a
    new = a._h if native else a
    if root._rs.replace_artist(old, new, sfid):
        a._rs_native_in = native


# the lists of figure-level artists (`FigureBase.get_children`) and the
# category the Rust figure gives the artists of each
_FIG_LISTS = (("artists", 0), ("lines", 2), ("patches", 3), ("texts", 4),
              ("images", 5), ("legends", 6))


def _rs_fig_mirror(fig, category):
    """The artists of (sub)figure *fig* of *category* in the Rust figure, in
    their order there."""
    return fig.__dict__.setdefault("_rs_fig_mirror", {}).setdefault(category, [])


def _rs_fig_handle(a):
    return a._h if a.__dict__.get("_rs_native_in") else a


def _rs_fig_attach(fig, a, category, owned=True):
    """Add figure-level artist *a* of (sub)figure *fig* to the Rust figure;
    *owned*: *fig* added it (its ``remove`` takes it out of the Rust figure
    too), not code adding it to the lists of *fig* itself."""
    root = fig.get_figure(root=True)
    sfid = fig.__dict__.get("_rs_sfid")
    native = _rs_fig_native(a, category)
    a._rs_native_in = native
    a._rs_switch = functools.partial(_rs_fig_switch, weakref.ref(root), category, sfid)
    if native:
        martist._DIRTY.discard(a)
        a._rs_sync()
        root._rs.add_artist(a._h, category, sfid)
    else:
        root._rs.add_artist(a, category, sfid)
    mirror = _rs_fig_mirror(fig, category)
    mirror.append(a)
    if not owned:
        return
    owner_list = a._remove_method

    def remove(artist):
        if isinstance(artist, mtext.Text):
            artist._rs_keep_renderer()
        owner_list(artist)
        _rs_fig_detach(fig, artist, category)

    a._remove_method = remove


def _rs_fig_detach(fig, a, category):
    """Take figure-level artist *a* of (sub)figure *fig* out of the Rust
    figure."""
    root = fig.get_figure(root=True)
    root._rs.remove_artist(_rs_fig_handle(a), fig.__dict__.get("_rs_sfid"))
    # (the Rust figure takes out all its entries)
    mirror = _rs_fig_mirror(fig, category)
    mirror[:] = [b for b in mirror if b is not a]


def _rs_fig_reconcile(fig):
    """Make the Rust figure hold the artists of the lists of (sub)figure
    *fig* and of its subfigures as they are: matplotlib draws what
    ``fig.artists``, ``fig.texts``, ... hold, which code can change itself
    (``fig.artists.append(a)``, ``fig.texts.clear()``)."""
    d = fig.__dict__
    for name, category in _FIG_LISTS:
        lst = d.get(name)
        if lst is None:
            continue
        mirror = _rs_fig_mirror(fig, category)
        if len(lst) == len(mirror) and all(map(operator.is_, lst, mirror)):
            continue
        ids = {id(a) for a in lst}
        for a in [b for b in mirror if id(b) not in ids]:
            _rs_fig_detach(fig, a, category)
        n = len(mirror)
        if (n > len(lst) or len(ids) != len(lst)
                or not all(map(operator.is_, lst[:n], mirror))):
            # moved or repeated: added again in their order
            for a in list(mirror):
                _rs_fig_detach(fig, a, category)
            n = 0
        for a in lst[n:]:
            # (one *fig* added and its list then lost and got back keeps
            # its ``remove``)
            _rs_fig_attach(fig, a, category, owned=False)
    for sf in fig.subfigs:
        _rs_fig_reconcile(sf)


def _rs_sync_subfigs(fig):
    """Mirror the zorder and visibility of the subfigures of *fig*."""
    root = fig.get_figure(root=True)
    for sf in fig.subfigs:
        sfid = sf.__dict__.get("_rs_sfid")
        if sfid is not None:
            root._rs.subfig_state(sfid, float(sf.zorder), bool(sf.get_visible()))
            _rs_sync_subfigs(sf)


def _patch_figure(FigureBase, Figure, SubFigure):
    orig_init = Figure.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        self._rs = _mplrs.Figure()
        self._rs_dirty = weakref.WeakSet()
        self._rs_drawing_depth = 0
        orig_init(self, *args, **kwargs)
        dpi = self._dpi
        self.bbox_inches = _FlushBbox(self.bbox_inches.get_points(), self)
        self.dpi_scale_trans = _FlushAffine2D(self).scale(dpi)
        self.dpi_scale_trans._rs_spec = "dpi"
        self.bbox = mtransforms.TransformedBbox(self.bbox_inches, self.dpi_scale_trans)
        self.bbox._rs_bbox_spec = "figure"
        self.figbbox = self.bbox
        self.transFigure = _FlushBboxTransformTo(self.bbox, self)
        self.transSubfigure = self.transFigure
        self.patch.set_transform(self.transSubfigure)
        self.patch.__dict__["_h"] = mpatches._RsPatchHandle(self._rs)
        martist._DIRTY.add(self.patch)
        martist._DIRTY.add(self)

    Figure.__init__ = __init__

    def _rs_sync(self):
        """Mirror the figure geometry into the Rust figure."""
        w, h = self.bbox_inches.size
        bo = getattr(self.transFigure, "_boxout", None)
        boxout = None if (bo is None or bo is self.bbox) else tuple(map(float, bo.extents))
        self._rs.mirror_state((float(w), float(h)), float(self._dpi), boxout)

    Figure._rs_sync = _rs_sync

    def _rs_sync_all(self, renderer=None):
        martist._DIRTY.add(self)
        self._rs.set_saving(bool(self.canvas.is_saving()))
        if renderer is not None:
            from .text import _WRAPPED
            for t in list(_WRAPPED):
                if t._wrap and t.get_figure(root=True) is self:
                    t._renderer = renderer
                    martist._DIRTY.add(t)
        martist._sync_dirty(self)

    Figure._rs_sync_all = _rs_sync_all

    def _rs_all_axes(self):
        """The axes of the figure and its subfigures, with their child axes,
        in the order matplotlib draws them, and so applies their locators:
        those of a figure (axes and subfigures) and of an axes (child axes)
        sorted by zorder, the child axes of an axes right after it."""
        out = []
        zorder = operator.attrgetter("zorder")

        def walk(axs):
            for ax in sorted(axs, key=zorder):
                out.append(ax)
                if ax.child_axes:
                    walk(ax.child_axes)

        def walk_fig(f):
            if not f.subfigs:
                walk(f._localaxes)
                return
            for a in sorted([*f._localaxes, *f.subfigs], key=zorder):
                if isinstance(a, FigureBase):
                    walk_fig(a)
                else:
                    walk([a])

        walk_fig(self)
        return out

    def draw(self, renderer):
        # docstring inherited
        if not self.get_visible():
            return
        from ._foreign import is_foreign, metrics
        foreign = is_foreign(renderer)
        with self._render_lock, metrics(renderer):
            # A draw to another renderer also clears stale. Retained Agg
            # frames must not survive that draw, even if it fails.
            self._rs_draw_count = getattr(self, "_rs_draw_count", 0) + 1
            # applies the aspect of all axes (as matplotlib does)
            self._get_draw_artists(renderer)
            try:
                renderer.open_group('figure', gid=self.get_gid())
                if self.axes and self.get_layout_engine() is not None:
                    try:
                        self.get_layout_engine().execute(self)
                    except ValueError:
                        pass
                    # We don't want to raise an error here, but we also don't
                    # want to fail to draw the figure.
                all_axes = _rs_all_axes(self)
                located = []
                for ax in all_axes:
                    at = ax._rs_prepare_draw(renderer)
                    if at is not None:
                        located.append((ax, at))
                _rs_draw_positions(located)
                _rs_title_axes(all_axes)
                _rs_label_axes(all_axes)
                _rs_fig_reconcile(self)
                _rs_sync_subfigs(self)
                self._rs_sync_all(renderer)
                _rs_sync_helper_axes(all_axes)
                stamp = mtext._rs_draw_begin(self, renderer)
                try:
                    with martist._rs_drawing(self, renderer):
                        if foreign:
                            self._rs.draw_foreign(renderer, stamp)
                        elif not getattr(renderer, "_rs_disabled", False):
                            self._rs.draw_into(renderer._renderer, stamp)
                        else:
                            self._rs.draw_disabled(stamp)
                    _rs_after_draw(self.axes)
                finally:
                    mtext._rs_draw_end(self)
                renderer.close_group('figure')
            finally:
                self.stale = False

            from ._foreign import warn_missing_glyphs
            warn_missing_glyphs()
            DrawEvent("draw_event", self.canvas, renderer)._process()

    draw.__doc__ = Figure.draw.__doc__
    Figure.draw = martist.allow_rasterization(draw)

    # -- axes ------------------------------------------------------------------
    orig_add_axes_internal = FigureBase._add_axes_internal

    @functools.wraps(orig_add_axes_internal)
    def _add_axes_internal(self, ax, key):
        ret = orig_add_axes_internal(self, ax, key)
        rs = ax.__dict__.get("_rs")
        if rs is not None:
            root = self.get_figure(root=True)
            sfid = self.__dict__.get("_rs_sfid")
            if sfid is None:
                root._rs.attach_axes(rs.uid)
            else:
                root._rs.subfig_add_axes(sfid, rs.uid)
        return ret

    FigureBase._add_axes_internal = _add_axes_internal

    orig_remove_axes = FigureBase._remove_axes

    @functools.wraps(orig_remove_axes)
    def _remove_axes(self, ax, owners):
        ret = orig_remove_axes(self, ax, owners)
        rs = ax.__dict__.get("_rs")
        if rs is not None:
            self.get_figure(root=True)._rs.detach_axes(rs.uid)
        return ret

    FigureBase._remove_axes = _remove_axes

    # -- figure-level artists ----------------------------------------------------
    def _wrap(name, category):
        orig = getattr(FigureBase, name)

        @functools.wraps(orig)
        def method(self, *args, **kwargs):
            ret = orig(self, *args, **kwargs)
            _rs_fig_attach(self, ret, category)
            return ret

        setattr(FigureBase, name, method)

    _wrap("add_artist", 0)
    _wrap("text", 4)
    _wrap("legend", 6)

    orig_figimage = Figure.figimage

    @functools.wraps(orig_figimage)
    def figimage(self, *args, **kwargs):
        ret = orig_figimage(self, *args, **kwargs)
        _rs_fig_attach(self, ret, 5)
        return ret

    Figure.figimage = figimage

    # -- subfigures -------------------------------------------------------------
    orig_add_subfigure = FigureBase.add_subfigure

    @functools.wraps(orig_add_subfigure)
    def add_subfigure(self, subplotspec, **kwargs):
        sf = orig_add_subfigure(self, subplotspec, **kwargs)
        root = self.get_figure(root=True)
        sfid = root._rs.new_subfigure(self.__dict__.get("_rs_sfid"))
        sf._rs_sfid = sfid
        root._rs.subfig_set_patch(sfid, sf.patch._h)
        sf.patch._rs_native_in = True
        martist._DIRTY.add(sf.patch)
        owner_remove = sf._remove_method

        def remove(s):
            owner_remove(s)
            root._rs.remove_subfigure(sfid)

        sf._remove_method = remove
        return sf

    FigureBase.add_subfigure = add_subfigure

    orig_clear = Figure.clear

    @functools.wraps(orig_clear)
    def clear(self, keep_observers=False):
        ret = orig_clear(self, keep_observers=keep_observers)
        self._rs.clear()
        self.__dict__.pop("_rs_fig_mirror", None)
        return ret

    Figure.clear = clear
