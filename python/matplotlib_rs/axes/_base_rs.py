"""
The Rust side of `matplotlib.axes._base._AxesBase`.

The Python Axes keeps all of matplotlib's state and logic (limits,
autoscaling, aspect, units, ...).  Each Axes owns an Axes of the Rust model
that mirrors the state needed for drawing (position, view and data limits)
and draws the axes with its spines, ticks, titles and children.  Children
the Rust core can draw itself (lines, patches, texts) are handed over as
Rust handles; any other artist is drawn by its own ``draw`` method.
"""

import contextlib
import functools
import math
import weakref

import numpy as np

from .. import _mplrs
from .. import artist as martist
from .. import cbook
from .. import lines as mlines
from .. import patches as mpatches
from .. import text as mtext
from .. import transforms as mtransforms


class _FlushBbox(mtransforms.Bbox):
    """A Bbox whose changes are mirrored to the Rust model at the next sync."""

    def __init__(self, points, owner, **kwargs):
        super().__init__(points, **kwargs)
        self._rs_owner_ref = weakref.ref(owner)

    def invalidate(self):
        owner = self._rs_owner_ref()
        if owner is not None:
            martist._DIRTY.add(owner)
        return super().invalidate()


_FlushBbox.__name__ = "Bbox"  # (as printed by transforms)


# methods whose overrides decide an artist's geometry, and the modules whose
# artists keep it up to date by marking themselves stale
_GEOMETRY_METHODS = ("get_path", "get_patch_transform", "get_xydata", "recache",
                     "_get_transformed_path", "get_text", "get_window_extent")
_CORE_MODULES = {"matplotlib_rs.lines", "matplotlib_rs.patches", "matplotlib_rs.text",
                 "matplotlib_rs.artist"}


def _rs_native(a):
    """Whether the Rust core draws *a* itself (instead of ``a.draw``)."""
    h = a.__dict__.get("_h")
    if not isinstance(h, (_mplrs.Line2D, _mplrs.Text, _mplrs.Patch)):
        return False
    cls = type(a)
    if isinstance(a, mlines.Line2D):
        base = mlines.Line2D
    elif isinstance(a, mtext.Text):
        base = mtext.Text
        if a.get_usetex() or a._bbox_patch is not None:
            return False
    elif isinstance(a, mpatches.Patch):
        base = mpatches.Patch
    else:
        return False
    # subclasses computing their transform at draw time (e.g. axline's)
    if cls.draw is not base.draw or cls.get_transform is not base.get_transform:
        return False
    # subclasses from elsewhere may compute their geometry when drawn (e.g.
    # the connectors of mpl_toolkits' mark_inset)
    for name in _GEOMETRY_METHODS:
        m = getattr(cls, name, None)
        if m is not None and getattr(m, "__module__", None) not in _CORE_MODULES:
            return False
    if a.get_path_effects() or a.get_agg_filter() is not None or a.get_rasterized():
        return False
    try:
        martist._rs_clip_path(a)
    except NotImplementedError:
        return False
    return True


def _rs_attach(ax, a):
    """Add child *a* (just appended to ``ax._children``) to the Rust axes."""
    native = _rs_native(a)
    a._rs_native_in = native
    a._rs_switch = functools.partial(_rs_switch_child, weakref.ref(ax))
    if native:
        martist._DIRTY.discard(a)
        a._rs_sync()
        ax._rs.add_child_raw(a._h)
    else:
        ax._rs.add_child_raw(a)


def _rs_after_draw(axs, children=True):
    """Mirror what the native draw of the axes *axs* (and their child axes,
    with *children*) changed in their Python texts: the positions of the
    titles (``_update_title_position``) and of the axis labels, the offset
    texts (as matplotlib's ``Axis.draw`` sets them) and the tick labels."""
    for ax in axs:
        if _rs_py_drawn(ax):
            continue
        xy, xoffset, yoffset, gens = ax._rs.drawn_text_state()
        for axis, gen in zip((ax.xaxis, ax.yaxis), gens):
            sync = getattr(axis, "_rs_sync_tick_views", None)
            if sync is not None:
                sync(gen)
        texts = (ax.title, ax._left_title, ax._right_title, ax.xaxis.label,
                 ax.yaxis.label, ax.xaxis.offsetText, ax.yaxis.offsetText)
        # An axes drawn at another position than its own (see
        # _rs_draw_positions) keeps the state its texts were given after it
        # was drawn in matplotlib, by the tight bbox the later locators took:
        # their Rust twins get it back.
        moved = ax.__dict__.get("_rs_draw_at") is not None
        for i, t in enumerate(texts):
            d = t.__dict__
            x, y = xy[2 * i], xy[2 * i + 1]
            snap = d.get("_rs_snap")
            if snap is not None:
                # (what the Rust text holds now, for the changes to push)
                snap["x"] = x
                snap["y"] = y
                if i >= 5:
                    snap["text"] = xoffset if i == 5 else yoffset
            if moved:
                martist._DIRTY.add(t)
                continue
            if x != d.get("_x"):
                d["_x"] = np.float64(x)
            if y != d.get("_y"):
                # (_update_title_position puts a title it does not move at
                # the float 1.0)
                d["_y"] = 1.0 if i < 3 and y == 1.0 else np.float64(y)
        if not moved:
            for t, s in ((texts[5], xoffset), (texts[6], yoffset)):
                if s != t.__dict__.get("_text"):
                    t.__dict__["_text"] = s
        if ax.__dict__.get("_rs_own_position"):
            # twins: the position of the last of them drawn
            p = ax._rs.get_position(False, False)
            if p != tuple(ax._position.get_points().ravel().tolist()):
                ax._position.set_points(np.array([p[:2], p[2:]], float))
        if children:
            _rs_after_draw(ax.child_axes)


def _rs_draw_positions(located):
    """Draw the axes of *located*, (axes, position) pairs of what
    ``_rs_prepare_draw`` returned for them, at the position their locator
    gave them: matplotlib draws each axes right after applying its locator,
    and the locators applied after it may move it again (they may apply its
    aspect without its locator, e.g. for its tight bbox)."""
    for ax, at in located:
        d = ax.__dict__
        at = None if ax._position.get_points().ravel().tolist() == at else tuple(at)
        if at != d.get("_rs_draw_at"):
            d["_rs"].set_draw_position(at)
            d["_rs_draw_at"] = at


def _rs_title_related(axs):
    """The Axes that place the titles of the axes *axs*, drawn without their
    figure, but are not drawn with them: their twins and the Axes of
    ``align_titles``, whose decorations ``_update_title_position`` updates."""
    from ._base import _AxesBase
    twins = _AxesBase._twinned_axes
    drawn = set(axs)
    related = {}
    for ax in axs:
        if _rs_py_drawn(ax):
            continue
        auto = ax._autotitlepos
        if auto is not None and not auto:
            continue
        if not any(t.get_text() for t in (ax.title, ax._left_title, ax._right_title)):
            continue
        fig = ax.get_figure(root=False)
        group = fig._align_label_groups["title"] if fig is not None else None
        for a in [*twins.get_siblings(ax),
                  *(group.get_siblings(ax) if group is not None else ())]:
            if a not in drawn and not _rs_py_drawn(a):
                related[a] = None
    return list(related)


def _rs_sync_helper_axes(axs):
    """Once the axes *axs* are in place for a draw: give the Rust axes what
    their locators read of the axes they belong to when those are other axes
    (see ``Axis._rs_sync_helper``), from their positions for this draw."""
    for ax in axs:
        for axis in ax._axis_map.values():
            sync = getattr(axis, "_rs_sync_helper", None)
            if sync is not None:
                sync()


def _rs_title_axes(axs):
    """Give the Rust axes of each of *axs* the Axes whose decorations place
    its titles: its child Axes, twins and the Axes of ``align_titles``, in
    the order ``_update_title_position`` iterates their set (as uids)."""
    from ._base import _AxesBase
    twins = _AxesBase._twinned_axes
    for ax in axs:
        d = ax.__dict__
        rs = d.get("_rs")
        if rs is None:
            continue
        fig = ax.get_figure(root=False)
        group = fig._align_label_groups["title"] if fig is not None else None
        order = None
        if ax.child_axes or ax in twins or (group is not None and ax in group):
            related = set()
            related.update(ax.child_axes)
            related.update(twins.get_siblings(ax))
            if group is not None:
                related.update(group.get_siblings(ax))
            order = [a.__dict__["_rs"].uid for a in related
                     if a.__dict__.get("_rs") is not None]
        if order or d.get("_rs_title_axes"):
            rs.set_title_axes(order or [])
            d["_rs_title_axes"] = bool(order)


def _rs_label_axes(axs):
    """Give the Rust axes of each of *axs* the other Axes whose tick labels
    place its x and y axis labels with its own: the Axes of
    ``align_xlabels`` and ``align_ylabels`` (see
    ``Axis._get_tick_boxes_siblings``), as uids."""
    for ax in axs:
        d = ax.__dict__
        rs = d.get("_rs")
        if rs is None:
            continue
        fig = ax.get_figure(root=False)
        groups = fig._align_label_groups if fig is not None else {}
        uids = []
        for name in ("x", "y"):
            group = groups.get(name)
            if group is None or ax not in group:
                uids.append(())
                continue
            uids.append(tuple(
                a.__dict__["_rs"].uid for a in group.get_siblings(ax)
                if a is not ax and a.__dict__.get("_rs") is not None
                and not _rs_py_drawn(a)))
        uids = tuple(uids)
        if uids != d.get("_rs_label_axes", ((), ())):
            rs.set_label_axes(list(uids[0]), list(uids[1]))
            d["_rs_label_axes"] = uids


def _rs_detach(ax, a):
    """Remove child *a* (just removed from ``ax._children``) from the Rust axes."""
    if isinstance(a, mtext.Text):
        a._rs_keep_renderer()
    rs = ax.__dict__.get("_rs") if ax is not None else None
    if rs is not None:
        rs.remove_child(a._h if a.__dict__.get("_rs_native_in") else a)


class _BatchCycle:
    """
    The slots of a `_Pending` whose lines have colours of the property cycle
    ("C1"), which matplotlib resolves as the lines draw: the batch has them
    as its prototypes resolved them.  Synced, as the artists with such
    colours are (see `.artist._rs_cycle_changed`), when the colours of the
    cycle change: the prototypes resolve them anew, and the batch and the
    handles made from it take them (all unchanged while the batch is not
    exploded).  The artists created once the batch is exploded are synced
    on their own (`_Pending._cycle_artists`).
    """

    def __init__(self, pending, slots):
        self._pending = weakref.ref(pending)
        self.slots = slots

    def get_figure(self, root=True):
        pending = self._pending()
        axes = None if pending is None else pending._axref()
        return None if axes is None else axes.get_figure(root=root)

    def _rs_sync(self):
        pending = self._pending()
        if pending is None or pending.dead:
            return
        for s in self.slots:
            if pending.exploded and pending.made[s] is not None:
                continue
            prototype = pending.slots[s]["prototype"]
            prototype._h.set_many(prototype._rs_props())
            pending.batch.set_line_colors(s, prototype._h)


class _Pending:
    """
    The artists of a plotting call (the components of a boxplot), created
    when they are first needed.

    The Rust axes has them as one child, an `_mplrs.ArtistBatch`, which draws
    them from arrays.  ``Axes._children`` has this object in their place until
    the list is read (`_RsChildren._expand`); the lists a plotting method
    returns (`_PendingList`) create the artists of their component only.

    An artist created here is an ordinary, independent artist with its own
    Rust handle.  While none of them is changed, the batch goes on drawing
    all the artists.  The first change (an artist marked stale, hence synced,
    or removed) replaces the batch by the handles of all its artists
    (`explode`), which are drawn one by one from then on.

    Artist *i* of slot *s* is child ``base + i * len(slots) + s`` of the Axes.
    A slot is a dict with the keys

    - ``prototype``: an artist with the class and the properties of the
      artists of the slot;
    - ``make``: ``make(handles, switch, dead)`` returns the *n* artists for
      their Rust handles; they call ``switch(artist)`` when they are synced
      (``_rs_switch``); *dead* tells that the Axes was cleared;
    - ``points``: the (N, 2) data of lines, for the data limits (None: the
      slot has no part in them);
    - ``finite``: whether `~.Axes.relim` may update the limits with
      ``points`` at once instead of artist by artist (see `limit_points`);

    and optionally

    - ``rects``: for Rectangles, the float arrays ``(x0, y0, x1, y1)`` of
      their bounds in data coordinates (as ``get_bbox`` gives them), for
      the search of the best place of a legend
      (`.Legend._auto_legend_data`);
    - ``first``: ``first()`` returns the attributes of the first artist
      that it does not share with the prototype (see `stand_in`);
    - ``lines``: for Line2D copies, ``(points, m)``: the (N, 2) data of the
      lines in their order, of *m* points each or, with a list *m* of
      offsets, from row ``m[i]`` to row ``m[i + 1]`` for line *i* (for the
      best place of a legend, as ``rects``).
    """

    def __init__(self, axes, batch, n, slots):
        self.axes = axes
        self._axref = weakref.ref(axes)
        self.batch = batch
        self.n = n
        self.slots = slots
        self.made = [None] * len(slots)
        self.exploded = False
        self.dead = False
        #: (axis name, columns, slot): the sticky edges of the artists of
        #: a slot, ``[c[i] for c in columns]`` for artist *i* (see
        #: `set_sticky`, `set_sticky_columns`)
        self.sticky = None
        #: (slot, labels): the labels of the first artists of a slot (see
        #: `set_labels`)
        self.labels = None
        #: the slots whose lines have colours of the property cycle (see
        #: `_BatchCycle`)
        self.cycle = None
        cycle = [s for s, slot in enumerate(slots)
                 if martist._rs_has_cycle_colors(slot["prototype"])]
        if cycle:
            self.cycle = _BatchCycle(self, cycle)
            martist._CYCLE_COLORED.add(self.cycle)

    def __len__(self):
        return self.n * len(self.slots)

    def _cycle_artists(self, s):
        """Note the artists created for slot *s* once the batch is exploded:
        on their own, they are synced again when the colours of the
        property cycle change, as other artists with such colours."""
        made = self.made[s]
        cycle = self.cycle
        if made is not None and cycle is not None and s in cycle.slots:
            for a in made:
                martist._CYCLE_COLORED.add(a)

    def explode(self):
        """Hand the Rust axes the handles of the artists instead of the batch."""
        if self.exploded:
            return
        self.exploded = True
        if self.cycle is not None:
            for s in self.cycle.slots:
                self._cycle_artists(s)
        children = self.axes._children
        if isinstance(children, _RsChildren) and self in children._packed:
            children._packed.remove(self)
        if not self.dead:
            try:
                self.axes._rs.explode_batch(self.batch)
            except ValueError:  # (the Rust axes is gone)
                pass

    def _switch(self, a):
        # An artist is about to be synced: it changed.
        if not self.exploded:
            self.explode()
        _rs_switch_child(self._axref, a)

    @cbook._gc_paused  # (many artists: see cbook._gc_paused)
    def slot_artists(self, s):
        """The artists of slot *s* (created if needed)."""
        made = self.made[s]
        if made is None:
            made = self.made[s] = self.slots[s]["make"](
                self.batch.handles(s), self._switch, self.dead)
            self._dress(s, made)
            if self.exploded:
                self._cycle_artists(s)
        return made

    def _dress(self, s, made, stand_in=False):
        """Give the first artists *made* of slot *s* what was set for them
        before they were created: face colors, sticky edges and labels (for
        a *stand_in* (see `stand_in`), leaving them to the artists)."""
        slot = self.slots[s]
        facecolors = slot.get("facecolors") if stand_in else slot.pop("facecolors", None)
        if facecolors is not None:
            for patch, rgba in zip(made, facecolors):
                patch._original_facecolor = patch._facecolor = rgba
        sticky = self.sticky
        if sticky is not None and sticky[2] == s:
            name, columns, _ = sticky
            if not stand_in:
                self.sticky = None
            pair = martist._XYPair
            rows = zip(*columns) if columns else ([] for _ in made)
            if name == "x":
                for a, edges in zip(made, rows):
                    a._sticky_edges = pair([*edges], [])
            else:
                for a, edges in zip(made, rows):
                    a._sticky_edges = pair([], [*edges])
        labels = self.labels
        if labels is not None and labels[0] == s:
            if not stand_in:
                self.labels = None
            for a, label in zip(made, labels[1]):  # (as Artist.set_label)
                a._label = label
                if not stand_in:
                    a._h.set("label", "" if label is None else label)

    def stand_in(self, s):
        """
        An object in the state of the first artist of slot *s*, which is not
        created: of its class, with the attributes it will have (from the
        slot's ``first()``, the attributes the artist does not share with
        the prototype), but sharing the Rust handle of the prototype.  It is
        to be read only (as `.Patch.update_from` reads the artist it copies);
        None if the artist exists, or the slot cannot tell.
        """
        slot = self.slots[s]
        first = slot.get("first")
        if first is None or self.made[s] is not None or self.dead or not self.n:
            return None
        proto = slot["prototype"]
        a = object.__new__(type(proto))
        a.__dict__.update(proto.__dict__)
        a.__dict__.update(first())
        self._dress(s, [a], stand_in=True)
        return a

    @cbook._gc_paused
    def artists(self):
        """All the artists, in the order of the children."""
        nslots = len(self.slots)
        out = [None] * len(self)
        for s in range(nslots):
            out[s::nslots] = self.slot_artists(s)
        return out

    def existing(self):
        """The artists created so far, in the order of the children."""
        made = [m for m in self.made if m is not None]
        if not made:
            return ()
        if len(made) == 1:
            return made[0]
        return [a for group in zip(*made) for a in group]

    def set_sticky(self, s, name, lower, upper):
        """Give artist *i* of slot *s* the sticky edges ``[lower[i], upper[i]]``
        on the *name* axis (and no others)."""
        if self.made[s] is None and self.sticky is None:
            self.sticky = (name, [lower, upper], s)
            return
        for a, lo, hi in zip(self.slot_artists(s), lower, upper):
            getattr(a.sticky_edges, name).extend([lo, hi])

    def set_sticky_columns(self, s, name, columns):
        """Before the artists of slot *s* are created: give artist *i* the
        sticky edges ``[c[i] for c in columns]`` on the *name* axis (and no
        others)."""
        assert self.made[s] is None and self.sticky is None
        self.sticky = (name, columns, s)

    def clear_sticky(self, s):
        """``a.sticky_edges.x[:] = a.sticky_edges.y[:] = []`` for the
        artists of slot *s*; False (nothing done) if they were created."""
        if self.made[s] is not None:
            return False
        sticky = self.sticky
        if sticky is not None and sticky[2] != s:
            return False
        self.sticky = ("x", [], s)
        clear = getattr(self.batch, "clear_sticky", None)
        if clear is not None:
            clear(s)
        return True

    def set_labels(self, s, labels):
        """``artist.set_label(label)`` for the first artists of slot *s*."""
        if self.made[s] is None and self.labels is None:
            self.labels = (s, [None if label is None else str(label) for label in labels])
            return
        for a, label in zip(self.slot_artists(s), labels):
            a.set_label(label)

    def pending_sticky(self, name):
        """The sticky edges on the *name* axis of the artists not created."""
        sticky = self.sticky
        if sticky is not None and sticky[0] == name and sticky[1]:
            if len(sticky[1]) == 1:
                return sticky[1][0]
            return [v for column in sticky[1] for v in column]
        return ()

    def limit_points(self, visible_only):
        """The points that count for the data limits when no artist has been
        created (and so none changed), one array per slot, or None: the
        artists tell (`~.Axes.relim` updates the limits with them in the
        place of the artists among the children)."""
        if any(m is not None for m in self.made):
            return None
        out = []
        for slot in self.slots:
            points = slot["points"]
            if points is not None and (not visible_only or slot["prototype"].get_visible()):
                if not slot["finite"]:
                    return None
                out.append(points)
        return out

    def make_labelled(self):
        """Create the artists that a legend may show (those of the slots
        whose label does not start with an underscore, or with labels of
        their own)."""
        for s, slot in enumerate(self.slots):
            label = slot["prototype"].get_label()
            if self.made[s] is None and (
                    label and not label.startswith("_")
                    or self.labels is not None and self.labels[0] == s):
                self.slot_artists(s)

    def count(self, check):
        """The number of artists that satisfy *check* (a test of their type)."""
        return self.n * sum(bool(check(slot["prototype"])) for slot in self.slots)

    def make_layout_artists(self, for_union, known=None):
        """
        Create the artists that `~.Axes.get_default_bbox_extra_artists`
        gives: those visible, in the layout and not fully clipped to the
        Axes, whose clip box is not the Axes bbox (the artists not created
        are clipped by the Axes, see `_clipped_by_axes`: the two boxes differ
        by rounding, or the Axes has moved).  *for_union*: they are for the
        union of `~.Axes.get_tightbbox` only, of which the Bbox *known* is a
        part (see `_known_union`; None: no part is known): the artists whose
        tight boxes, inside their clip box, leave it as it is are not created.
        """
        if self.dead:
            return
        for s, slot in enumerate(self.slots):
            proto = slot["prototype"]  # (the artists not created are as it is)
            if (self.made[s] is None and proto.get_visible() and proto.get_in_layout()
                    and not proto._fully_clipped_to_axes()
                    and not (for_union and known is not None
                             and _inside_for_union(proto.get_clip_box(), known))):
                self.slot_artists(s)


@cbook._fills_when_read
class _PendingList(list):
    """
    A list of artists a plotting method returns (``boxplot(...)["boxes"]``)
    that are created when the list is first read: the artists of the slots
    *slots* of *pending*, taken in turn (slot 0 of box 0, slot 1 of box 0, ...),
    then the artists *tail* (created already).
    """

    __slots__ = ("_pending", "_pending_slots", "_tail")

    def __init__(self, pending, slots, tail=()):
        super().__init__()
        self._pending = pending
        self._pending_slots = slots
        self._tail = tail

    def _fill(self):
        pending = self._pending
        if pending is not None:
            self._pending = None
            parts = [pending.slot_artists(s) for s in self._pending_slots]
            if len(parts) == 1:
                list.extend(self, parts[0])
            else:
                list.extend(self, [a for group in zip(*parts) for a in group])
            list.extend(self, self._tail)
            self._tail = ()

    def _one_slot(self):
        """The `_Pending` of this list if it has the artists of one slot only,
        not created yet; else None."""
        if self._pending is None or len(self._pending_slots) != 1 or self._tail:
            return None
        return self._pending

    def _set_facecolors(self, colors):
        """Install resolved patch fills without creating individual boxes."""
        pending = self._one_slot()
        if pending is None:
            return False
        slot, = self._pending_slots
        if not pending.batch.set_facecolors(slot, colors):
            return False
        pending.slots[slot]["facecolors"] = colors
        return True

    def _stand_in(self):
        """`_Pending.stand_in` for the first artist of this (one-slot) list,
        or None."""
        pending = self._one_slot()
        if pending is None:
            return None
        return pending.stand_in(self._pending_slots[0])

    def _set_labels(self, labels):
        """`_Pending.set_labels` for the artists of this (one-slot) list;
        False if the artists were already created."""
        pending = self._one_slot()
        if pending is None:
            return False
        pending.set_labels(self._pending_slots[0], labels)
        return True

    def _set_sticky(self, name, lower, upper):
        """`_Pending.set_sticky` for the artists of this (one-slot) list;
        False if the artists were already created."""
        pending = self._one_slot()
        if pending is None:
            return False
        pending.set_sticky(self._pending_slots[0], name, lower, upper)
        return True

    def _clear_sticky(self):
        """`_Pending.clear_sticky` for the artists of this (one-slot) list;
        False if the artists were already created."""
        pending = self._one_slot()
        if pending is None:
            return False
        return pending.clear_sticky(self._pending_slots[0])

    def __len__(self):
        pending = self._pending
        if pending is not None:
            return pending.n * len(self._pending_slots) + len(self._tail)
        return list.__len__(self)

    def __reduce_ex__(self, protocol):
        self._fill()
        return (list, (list(self),))


class _RsChildren(list):
    """``Axes._children``, keeping the children of the Rust axes in step.

    matplotlib adds children by appending to this list (and removes them
    through ``_remove_method = _children.remove``).  ``clear`` does not
    notify: matplotlib only clears a list it has already swapped out, after
    the Rust axes has been cleared.

    The list may hold `_Pending` objects in place of artists not created yet
    (``_extra`` counts the artists they stand for, less the objects
    themselves).  Reading the list creates the artists; ``len``, ``append``
    and the methods below do not.  ``_packed`` are the `_Pending` whose
    artists the Rust axes draws as one batch.
    """

    __slots__ = ("_axref", "_extra", "_holders", "_packed")

    def __init__(self, ax, items=()):
        super().__init__()
        self._axref = weakref.ref(ax)
        self._extra = 0
        self._holders = 0
        self._packed = []
        self.extend(items)

    # -- artists created when they are needed --------------------------------

    def _add_pending(self, pending):
        """Add the artists of *pending* (a `_Pending`), after the children."""
        list.append(self, pending)
        self._extra += len(pending) - 1
        self._holders += 1
        self._packed.append(pending)
        self._axref()._rs.add_child_raw(pending.batch)

    def _expand(self):
        """Create the artists that are not, in their places."""
        if self._holders:
            items = []
            for a in list.__iter__(self):
                if type(a) is _Pending:
                    items.extend(a.artists())
                else:
                    items.append(a)
            list.__setitem__(self, slice(None), items)
            self._extra = self._holders = 0

    def _unpack(self):
        """Create the artists and give their handles to the Rust axes: a
        child is about to be removed or moved."""
        self._expand()
        for pending in list(self._packed):
            pending.explode()

    def _detach_pending(self):
        """The Axes is being cleared: artists created later have no Axes."""
        for pending in self._packed:
            pending.exploded = True
        self._packed = []
        if self._holders:
            items = []
            for a in list.__iter__(self):
                if type(a) is _Pending:
                    a.dead = a.exploded = True
                    items.extend(a.existing())
                else:
                    items.append(a)
            list.__setitem__(self, slice(None), items)
            self._extra = self._holders = 0

    def _existing(self):
        """The children that exist as Python objects, in order."""
        if not self._holders:
            return list.__iter__(self)
        items = []
        for a in list.__iter__(self):
            if type(a) is _Pending:
                items.extend(a.existing())
            else:
                items.append(a)
        return items

    def _pending(self):
        """The `_Pending` whose artists are not all in the list."""
        if not self._holders:
            return ()
        return [a for a in list.__iter__(self) if type(a) is _Pending]

    def _count(self, check):
        """``sum(check(a) for a in self)`` for a *check* of the artist types."""
        return sum(a.count(check) if type(a) is _Pending else bool(check(a))
                   for a in list.__iter__(self))

    def __len__(self):
        return list.__len__(self) + self._extra

    def __reduce_ex__(self, protocol):
        self._expand()
        return super().__reduce_ex__(protocol)

    # -- the list ------------------------------------------------------------

    def append(self, a):
        super().append(a)
        ax = self._axref()
        if ax is not None:
            _rs_attach(ax, a)

    def extend(self, items):
        for a in items:
            self.append(a)

    def insert(self, i, a):
        self._unpack()
        super().insert(i, a)
        ax = self._axref()
        if ax is not None:
            _rs_attach(ax, a)

    def remove(self, a):
        self._unpack()
        super().remove(a)
        _rs_detach(self._axref(), a)

    def pop(self, i=-1):
        self._unpack()
        a = super().pop(i)
        _rs_detach(self._axref(), a)
        return a

    def __delitem__(self, i):
        self._unpack()
        items = list.__getitem__(self, i) if isinstance(i, slice) else [list.__getitem__(self, i)]
        super().__delitem__(i)
        for a in items:
            _rs_detach(self._axref(), a)

    def clear(self):
        # (of a list that is not an Axes' any more: see the class docstring)
        super().clear()
        self._extra = self._holders = 0
        self._packed = []


def _expanded(name, unpack=False):
    method = getattr(list, name)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if unpack:
            self._unpack()
        else:
            self._expand()
        return method(self, *args, **kwargs)

    return wrapper


for _name in ("__iter__", "__getitem__", "__contains__", "__reversed__", "__eq__", "__ne__",
              "__lt__", "__le__", "__gt__", "__ge__", "__add__", "__mul__", "__rmul__",
              "__repr__", "__sizeof__", "index", "count", "copy"):
    setattr(_RsChildren, _name, _expanded(_name))
for _name in ("__setitem__", "__iadd__", "__imul__", "sort", "reverse"):
    setattr(_RsChildren, _name, _expanded(_name, unpack=True))
del _name


def _radd(self, other):
    # (``[...] + children``, which list would do by reading the items directly)
    self._expand()
    return other + list.copy(self) if isinstance(other, list) else NotImplemented


_RsChildren.__radd__ = _radd


def _existing_children(ax):
    """The children of *ax* that exist as Python objects: artists not yet
    created (see `_Pending`) are left out."""
    children = ax._children
    return children._existing() if isinstance(children, _RsChildren) else children


def _pending_children(ax):
    """The `_Pending` of *ax* whose artists are not all created."""
    children = ax._children
    return children._pending() if isinstance(children, _RsChildren) else ()


def _clipped_by_axes(a):
    """
    Whether artist *a* is clipped by the box of its Axes (that of
    ``set_clip_path(axes.patch)``) or by its patch, and so draws inside
    them: `~.Artist._fully_clipped_to_axes`, but for the extents of the clip
    box, which may differ from those of the Axes bbox (by rounding, or when
    the Axes has moved): layouts compare them when they need to know (see
    `_Pending.make_layout_artists`).
    """
    ax = a.axes
    clip_box = a.get_clip_box()
    clip_path = a.get_clip_path()
    return (ax is not None and a.get_clip_on()
            and (clip_box is not None or clip_path is not None)
            and (clip_box is None or getattr(clip_box, "_rs_clip_spec", None) == "axes")
            and (clip_path is None
                 or isinstance(clip_path, mtransforms.TransformedPatchPath)
                 and clip_path._patch is ax.patch))


def _known_union(ax, renderer):
    """
    A part of the union of `.Axes.get_tightbbox` known before the tight
    boxes of the artists are: the Axes bbox and the tight box of the Axes
    patch, of those the union has (`.Axes.get_default_bbox_extra_artists`
    gives the patch when it is visible, in the layout and not clipped);
    None if it has neither.  The box of the Axes' Rectangle patch is the
    clip box of the artists clipped by the Axes, bit for bit (both are the
    unit square through the patch transform).
    """
    boxes = [ax.bbox]
    patch = ax.patch
    if patch.get_visible() and patch.get_in_layout() and not patch._fully_clipped_to_axes():
        bbox = patch.get_tightbbox(renderer)
        if bbox is not None and bbox._is_finite():
            boxes.append(bbox)
    boxes = [b for b in boxes if b.width != 0 or b.height != 0]
    return mtransforms.Bbox.union(boxes) if boxes else None


def _inside_for_union(inner, outer):
    """
    Whether boxes inside the Bbox *inner* (the tight boxes of artists it
    clips, as `.Artist.get_tightbbox` intersects them with it) leave the
    union of boxes with the Bbox *outer* among them as it is, bit for bit,
    as `.Axes.get_tightbbox` unites them.  Each side of *inner* is inside
    that of *outer*, or the same nonzero value (a zero on both sides could
    give a -0.0 of one and the 0.0 of the other to the union).
    """
    (ox0, oy0), (ox1, oy1) = outer.get_points().tolist()
    if (not math.isfinite(ox0 + oy0 + ox1 + oy1)
            or ox1 - ox0 == 0 and oy1 - oy0 == 0):  # (outer is not in the union)
        return False
    (ix0, iy0), (ix1, iy1) = inner.get_points().tolist()
    if not math.isfinite(ix0 + iy0 + ix1 + iy1):  # (min and max would skip a NaN)
        return False
    for lo, hi, olo, ohi in ((min(ix0, ix1), max(ix0, ix1), min(ox0, ox1), max(ox0, ox1)),
                             (min(iy0, iy1), max(iy0, iy1), min(oy0, oy1), max(oy0, oy1))):
        if not ((lo > olo or lo == olo != 0) and (hi < ohi or hi == ohi != 0)):
            return False
    return True


def _rs_switch_child(axref, a):
    """Swap a child between native and Python drawing (keeping its place)."""
    ax = axref()
    native = _rs_native(a)
    if ax is None or native == a.__dict__.get("_rs_native_in"):
        return
    old = a._h if a._rs_native_in else a
    new = a._h if native else a
    if ax._rs.replace_child(old, new):
        a._rs_native_in = native


def _rs_attr(name):
    """An attribute mirrored into the Rust axes (by ``_rs_sync``)."""
    key = "_rs_attr_" + name

    def getter(self):
        return self.__dict__.get(key)

    def setter(self, v):
        self.__dict__[key] = v
        martist._DIRTY.add(self)

    return property(getter, setter)


def _rs_py_drawn(ax):
    """Whether *ax* is drawn by matplotlib's Python code rather than by the
    Rust core: non-rectilinear projections (polar, geo, 3d), axes with their
    own children (mpl_toolkits.axisartist) and classes that draw in Python
    (``_rs_draw_in_python``: the host and parasite axes of
    mpl_toolkits.axes_grid1, whose host draws the children of its parasites
    with its own)."""
    from ._base import _AxesBase
    cls = type(ax)
    return (ax.name != "rectilinear" or cls.get_children is not _AxesBase.get_children
            or getattr(cls, "_rs_draw_in_python", False))


def _patch_axes_base(cls):
    orig_draw = cls.draw
    orig_set_figure = cls.set_figure
    orig_init_axis = cls._init_axis

    def _init_axis(self):
        if not _rs_py_drawn(self):
            return orig_init_axis(self)
        # axes drawn by Python use matplotlib's own Axis (see _axis_py.py)
        from .. import _axis_py
        self.xaxis = _axis_py.XAxis(self, clear=False)
        self.spines.bottom.register_axis(self.xaxis)
        self.spines.top.register_axis(self.xaxis)
        self.yaxis = _axis_py.YAxis(self, clear=False)
        self.spines.left.register_axis(self.yaxis)
        self.spines.right.register_axis(self.yaxis)

    _init_axis.__doc__ = orig_init_axis.__doc__
    cls._init_axis = _init_axis
    orig_set_lim_and_transforms = cls._set_lim_and_transforms
    orig_clear = cls._AxesBase__clear
    orig_gen_axes_patch = cls._gen_axes_patch

    def set_figure(self, fig):
        martist.Artist.set_figure(self, fig)
        if self.__dict__.get("_rs") is None:
            root = fig.get_figure(root=True)
            uid = root._rs.new_axes(tuple(map(float, self._position.bounds)))
            self._rs = root._rs.axes(uid)
            if _rs_py_drawn(self):
                self._rs.set_ext_draw(self)
                # (it is as `cla` leaves it, and all that is drawn is here)
                self.__dict__["_rs_is_clear"] = True
        self._position = _FlushBbox(self._position.get_points(), self)
        if fig.transSubfigure is not fig.get_figure(root=True).transFigure:
            from .._live import PyTransformRef
            self._rs.set_trans_subfigure(("py", PyTransformRef(fig.transSubfigure)))
        self.bbox = mtransforms.TransformedBbox(self._position, fig.transSubfigure)
        self.bbox._rs_clip_spec = "axes"
        self.bbox._rs_bbox_spec = "axes"
        # these will be updated later as data is added
        self.dataLim = _FlushBbox(mtransforms.Bbox.null().get_points(), self)
        self._viewLim = _FlushBbox(mtransforms.Bbox.unit().get_points(), self)
        self.transScale = mtransforms.TransformWrapper(
            mtransforms.IdentityTransform())
        self._set_lim_and_transforms()
        martist._DIRTY.add(self)

    set_figure.__doc__ = orig_set_figure.__doc__
    cls.set_figure = set_figure

    def _set_lim_and_transforms(self):
        orig_set_lim_and_transforms(self)
        if _rs_py_drawn(self):
            return
        self.transAxes._rs_spec = "axes"
        self.transData._rs_spec = "data"

    _set_lim_and_transforms.__doc__ = orig_set_lim_and_transforms.__doc__
    cls._set_lim_and_transforms = _set_lim_and_transforms

    def _gen_axes_patch(self):
        p = orig_gen_axes_patch(self)
        p._rs_axes_patch = True
        return p

    _gen_axes_patch.__doc__ = orig_gen_axes_patch.__doc__
    cls._gen_axes_patch = _gen_axes_patch

    def __clear(self):
        rs = self._rs
        children = self.__dict__.get("_children")
        if isinstance(children, _RsChildren):
            children._detach_pending()
            for a in children._existing():
                if isinstance(a, mtext.Text):
                    a._rs_keep_renderer()
        for axis in self.__dict__.get("_axis_map", {}).values():
            # (the views of the ticks that cla drops keep their locations)
            forget = getattr(axis, "_rs_forget_ticks", None)
            if forget is not None:
                forget()
        if not self.__dict__.pop("_rs_is_clear", False):
            rs.cla()
        self.__dict__["_rs_clearing"] = True
        try:
            orig_clear(self)
        finally:
            del self.__dict__["_rs_clearing"]
        if not _rs_py_drawn(self):
            # (axes drawn by Python draw their children themselves, and may
            # change them while drawing, e.g. parasite axes)
            self._children = _RsChildren(self, self._children)
        else:
            # (the core draws neither the titles nor the patch)
            for t in (self.title, self._left_title, self._right_title):
                t._rs_native_in = False
            martist._DIRTY.add(self)
            return
        for loc, t in (("center", self.title), ("left", self._left_title),
                       ("right", self._right_title)):
            rs.set_title_handle(loc, t._h)
            t._rs_native_in = True
            # (pushed at the next sync: its changes so far were not queued,
            # see Artist.stale)
            martist._DIRTY.add(t)
        # matplotlib sets the spine positions when it creates the first
        # ticks; the Rust core creates the ticks itself.
        for spine in self.spines.values():
            spine._ensure_position_is_set()
        self.patch.__dict__["_h"] = mpatches._RsPatchHandle(rs)
        martist._DIRTY.add(self.patch)
        martist._DIRTY.add(self)

    cls._AxesBase__clear = __clear

    def _rs_sync(self):
        """Mirror position and limits into the Rust axes."""
        p = self._position
        o = self._originalPosition
        v = self._viewLim
        d = self.dataLim
        mp = d.minpos
        self._rs.mirror_state(
            tuple(map(float, p.extents)), tuple(map(float, o.extents)),
            tuple(map(float, v.extents)), tuple(map(float, d.extents)),
            (float(mp[0]), float(mp[1])), float(self.zorder), bool(self.get_visible()),
            bool(self.axison), bool(self._frameon),
            None if self._autotitlepos is None else bool(self._autotitlepos),
            None if self._rasterization_zorder is None else float(self._rasterization_zorder))

    cls._rs_sync = _rs_sync

    def _rs_prepare_draw(self, renderer):
        """What matplotlib's ``Axes.draw`` does before drawing children.

        Returns the active position an axes not twinned gets from its axes
        locator (for `_rs_draw_positions`), else None."""
        if _rs_py_drawn(self):
            martist._DIRTY.add(self)
            return None
        self._unstale_viewLim()
        locator = self.get_axes_locator()
        self.apply_aspect(locator(self, renderer) if locator else None)
        # apply_aspect sets the positions of all twins, which follow the
        # last of them applied: each applies them again as it is drawn.
        d = self.__dict__
        twins = self._twinned_axes
        at = None
        if self in twins:
            d["_rs"].set_own_position([
                (a.__dict__["_rs"].uid, tuple(a._position.get_points().ravel().tolist()))
                for a in twins.get_siblings(self) if a.__dict__.get("_rs") is not None])
            d["_rs_own_position"] = True
        else:
            if d.get("_rs_own_position"):
                d["_rs"].set_own_position([])
                d["_rs_own_position"] = False
            if locator is not None:
                at = self._position.get_points().ravel().tolist()
        if at is None and d.get("_rs_draw_at") is not None:
            d["_rs"].set_draw_position(None)
            d["_rs_draw_at"] = None
        self._rs_sync_title_decorations()
        return at

    cls._rs_prepare_draw = _rs_prepare_draw

    def _rs_sync_title_decorations(self):
        """Give the Rust axes what places titles besides its axes: a
        colorbar's outline (with its extensions), and the tickers."""
        d = self.__dict__
        outline = self.spines._dict.get("outline")
        if outline is not None:
            d["_rs"].set_outline_box(
                tuple(map(float, outline.get_window_extent().extents)))
            d["_rs_outline_box"] = True
        elif d.get("_rs_outline_box"):
            d["_rs"].set_outline_box(None)
            d["_rs_outline_box"] = False
        for axis in self._axis_map.values():
            axis._rs_sync_tickers()
        martist._DIRTY.add(self)

    cls._rs_sync_title_decorations = _rs_sync_title_decorations

    def _rs_prepare_related(self):
        """What ``_update_title_position`` of an Axes drawn without its
        figure does to this twin or Axes of ``align_titles`` of it (see
        ``_rs_title_related``): the tight bbox of its x axis (on top) and y
        axis, when shown, unstales its view limits; it isn't drawn."""
        self._rs_sync_title_decorations()
        # (read from the Rust axis, as Axis.get_ticks_position reads it,
        # without making views of the ticks)
        on_top = (self.__dict__["_rs"].axis_get("x", "ticks_position") in ("top", "unknown")
                  or self.xaxis.get_label_position() == "top")
        if (on_top and self.xaxis.get_visible()) or self.yaxis.get_visible():
            self._unstale_viewLim()

    cls._rs_prepare_related = _rs_prepare_related

    def _rs_title_extents(self, target):
        """What ``_update_title_position`` takes from this Python-drawn axes
        to place the titles of a related axes drawn by the Rust core: the top
        of its x-axis decorations on top (else of its box, or colorbar
        outline) and the extents of its y-axis offset text, or None."""
        with contextlib.ExitStack() as stack:
            renderer = target
            if isinstance(target, _mplrs.RendererAgg):
                renderer = stack.enter_context(martist._rs_renderer_for(target))
            bb = None
            if (self.xaxis.get_ticks_position() in ['top', 'unknown'] or
                    self.xaxis.get_label_position() == 'top'):
                bb = self.xaxis.get_tightbbox(renderer)
            if bb is None:
                bb = self.spines.get("outline", self).get_window_extent()
            self.yaxis.get_tightbbox(renderer)  # update offsetText
            offset = None
            if (self.yaxis.offsetText.get_visible()
                    and self.yaxis.offsetText.get_text()):
                offset = tuple(map(float, self.yaxis.offsetText.get_tightbbox(
                    renderer).extents))
        return float(bb.ymax), offset

    cls._rs_title_extents = _rs_title_extents

    def draw(self, renderer):
        # Normally drawn by the Rust core as part of the figure.
        if _rs_py_drawn(self):
            return orig_draw(self, renderer)
        if not self.get_visible():
            return
        from .._foreign import is_foreign, metrics
        with metrics(renderer):
            axs = [self]
            for ax in axs:
                axs.extend(ax.child_axes)
            # (the child axes apply their aspect as they are drawn)
            located = []
            for ax in axs:
                at = ax._rs_prepare_draw(renderer)
                if at is not None:
                    located.append((ax, at))
            _rs_draw_positions(located)
            related = _rs_title_related(axs)
            for ax in related:
                ax._rs_prepare_related()
            _rs_title_axes(axs)
            _rs_label_axes(axs)
            fig = self.get_figure(root=True)
            fig._rs_sync_all(renderer)
            _rs_sync_helper_axes(axs)
            stamp = mtext._rs_draw_begin(fig, renderer)
            try:
                with martist._rs_drawing(fig, renderer):
                    if is_foreign(renderer):
                        self._rs.draw_foreign(renderer, stamp)
                    elif not renderer._rs_disabled:
                        self._rs.draw_into(renderer._renderer, stamp)
                _rs_after_draw([self])
                _rs_after_draw(related, children=False)
            finally:
                mtext._rs_draw_end(fig)
        self.stale = False

    cls.draw = martist.allow_rasterization(draw)

    # child axes (insets, secondary axes) are drawn among the children
    orig_add_child_axes = cls.add_child_axes

    @functools.wraps(orig_add_child_axes)
    def add_child_axes(self, ax):
        ret = orig_add_child_axes(self, ax)
        crs = ax.__dict__.get("_rs")
        if crs is not None:
            self._rs.add_child_axes(crs.uid)
        return ret

    cls.add_child_axes = add_child_axes

    # the legend is drawn with the children (after the child axes, as
    # get_children gives it)
    def _get_legend_(self):
        return self.__dict__.get("_rs_legend_")

    def _set_legend_(self, leg):
        rs = self.__dict__.get("_rs")
        self.__dict__["_rs_legend_"] = leg
        if rs is not None:
            rs.set_legend_ext(leg)

    cls.legend_ = property(_get_legend_, _set_legend_)

    # -- plain attributes that the Rust axes needs ------------------------------
    cls.axison = _rs_attr("axison")
    cls._frameon = _rs_attr("frameon")
    cls._autotitlepos = _rs_attr("autotitlepos")

    def __del__(self):
        rs = self.__dict__.get("_rs")
        if rs is not None:
            try:
                rs.figure().delaxes(rs.uid)
            except Exception:
                pass

    cls.__del__ = __del__
