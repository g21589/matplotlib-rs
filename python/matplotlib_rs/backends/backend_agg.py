"""
The Agg backend of matplotlib_rs.

`RendererAgg` keeps the API of matplotlib's Agg renderer; the drawing
primitives run in the Rust port of Agg.  Figures are drawn by the Rust core;
Python artists that the core does not implement are drawn by their own
``draw`` method through a `RendererAgg` that proxies the figure's renderer.

Parts of this file are from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB).
"""

from contextlib import contextmanager, nullcontext
import io
from itertools import chain
import math
import os

import numpy as np

import matplotlib_rs as mpl
from matplotlib_rs import _api, artist, cbook, _mplrs, _png
from matplotlib_rs.backend_bases import (
    _Backend, FigureCanvasBase, FigureManagerBase, RendererBase)
from matplotlib_rs.font_manager import fontManager as _fontManager, get_font
from matplotlib_rs.ft2font import LoadFlags, RenderMode
from matplotlib_rs.colors import to_rgba
from matplotlib_rs.path import Path
from matplotlib_rs.transforms import Bbox, BboxBase, _affine_matrix


def get_hinting_flag():
    mapping = {
        'default': LoadFlags.DEFAULT,
        'no_autohint': LoadFlags.NO_AUTOHINT,
        'force_autohint': LoadFlags.FORCE_AUTOHINT,
        'no_hinting': LoadFlags.NO_HINTING,
        True: LoadFlags.FORCE_AUTOHINT,
        False: LoadFlags.NO_HINTING,
        'either': LoadFlags.DEFAULT,
        'native': LoadFlags.NO_AUTOHINT,
        'auto': LoadFlags.FORCE_AUTOHINT,
        'none': LoadFlags.NO_HINTING,
    }
    return mapping[mpl.rcParams['text.hinting']]


# ---------------------------------------------------------------------------
# argument conversion for the Rust renderer


def _matrix(transform):
    if transform is None:
        return np.eye(3)
    if hasattr(transform, "get_matrix"):
        return np.ascontiguousarray(transform.get_matrix(), dtype=float)
    return np.ascontiguousarray(transform, dtype=float)


def _vertices(path):
    return np.ascontiguousarray(path.vertices, dtype=float).reshape(-1, 2)


def _codes(path):
    c = path.codes
    return None if c is None else np.ascontiguousarray(c, dtype=np.uint8)


def _gc_dict(gc):
    """The attributes of a GraphicsContext read by matplotlib's Agg."""
    off, dashes = gc.get_dashes()
    d = {
        "linewidth": float(gc._linewidth),
        "alpha": float(gc._alpha),
        "forced_alpha": bool(gc._forced_alpha),
        "rgb": tuple(map(float, gc._rgb)),
        "antialiased": bool(gc._antialiased),
        "capstyle": gc._capstyle.name,
        "joinstyle": gc._joinstyle.name,
        "dashes": (0.0 if off is None else float(off),
                   None if dashes is None else [float(v) for v in dashes]),
        "snap": gc.get_snap(),
    }
    cr = gc._cliprect
    if cr is not None:
        (x0, y0), (x1, y1) = np.asarray(cr, dtype=float) if not isinstance(cr, BboxBase) \
            else cr.get_points()
        d["cliprect"] = (float(x0), float(y0), float(x1), float(y1))
    tpath, tr = gc.get_clip_path()
    if tpath is not None:
        d["clippath"] = (_vertices(tpath), _codes(tpath), _matrix(tr), tpath.vertices)
    hp = gc.get_hatch_path()
    if hp is not None:
        hc = gc.get_hatch_color()
        d["hatch"] = (_vertices(hp), _codes(hp),
                      (0.0, 0.0, 0.0, 0.0) if hc is None else tuple(map(float, hc)),
                      float(gc.get_hatch_linewidth()))
    sk = gc.get_sketch_params()
    if sk is not None:
        d["sketch"] = tuple(map(float, sk))
    return d


def _face(rgbFace):
    if rgbFace is None:
        return None
    return tuple(map(float, rgbFace))


def _fontprops(prop):
    from matplotlib_rs.text import _rs_fontprops
    return _rs_fontprops(prop)


class RendererAgg(RendererBase):
    """
    The renderer handles all the drawing primitives using a graphics
    context instance that controls the colors/styles.
    """

    def __init__(self, width, height, dpi, *, _target=None):
        super().__init__()
        self.dpi = dpi
        self.width = width
        self.height = height
        if _target is None:
            _target = _mplrs.RendererAgg(int(width), int(height), dpi)
        self._renderer = _target
        self._filter_renderers = []
        self._mathtext_parser = None
        self.bbox = Bbox.from_bounds(0, 0, self.width, self.height)

    @classmethod
    def _for_target(cls, target):
        """A renderer drawing on the renderer of a figure draw in progress."""
        return cls(target.width, target.height, target.dpi, _target=target)

    @property
    def mathtext_parser(self):
        if self._mathtext_parser is None:
            from matplotlib_rs.mathtext import MathTextParser
            self._mathtext_parser = MathTextParser('path')
        return self._mathtext_parser

    @property
    def _rs_disabled(self):
        return bool(self.__dict__.get("_rs_disabled_flag")) or self._renderer.disabled

    @contextmanager
    def _draw_disabled(self):
        with super()._draw_disabled(), cbook._setattr_cm(self, _rs_disabled_flag=True):
            yield

    def __getstate__(self):
        return {'width': self.width, 'height': self.height, 'dpi': self.dpi}

    def __setstate__(self, state):
        self.__init__(state['width'], state['height'], state['dpi'])

    # -- primitives ----------------------------------------------------------
    def draw_path(self, gc, path, transform, rgbFace=None):
        # docstring inherited
        nmax = mpl.rcParams['agg.path.chunksize']  # here at least for testing
        npts = path.vertices.shape[0]

        if (npts > nmax > 100 and path.should_simplify and
                rgbFace is None and gc.get_hatch() is None):
            nch = np.ceil(npts / nmax)
            chsize = int(np.ceil(npts / nch))
            i0 = np.arange(0, npts, chsize)
            i1 = np.zeros_like(i0)
            i1[:-1] = i0[1:] - 1
            i1[-1] = npts
            for ii0, ii1 in zip(i0, i1):
                v = path.vertices[ii0:ii1, :]
                c = path.codes
                if c is not None:
                    c = c[ii0:ii1]
                    c[0] = Path.MOVETO  # move to end of last chunk
                p = Path(v, c)
                p.simplify_threshold = path.simplify_threshold
                self._draw_path(gc, p, transform, rgbFace)
        else:
            self._draw_path(gc, path, transform, rgbFace)

    def _draw_path(self, gc, path, transform, rgbFace):
        self._renderer.draw_path(
            _gc_dict(gc), _vertices(path), _codes(path), bool(path.should_simplify),
            float(path.simplify_threshold), _matrix(transform), _face(rgbFace))

    def __init_subclass__(cls):
        # (which may draw paths differently)
        super().__init_subclass__()
        cls._rs_draw_plain_line = None
        cls._rs_draw_segment = None
        cls._rs_draw_plain_patch = None

    def _rs_draw_plain_line(self, line):
        """
        Draw what `.Line2D.draw` draws, for a solid line without markers (or
        nothing for one without either): the same as with a graphics context.
        Returns False, drawing nothing, for any other line.
        """
        path = line._path
        if line._subslice or path is None or len(path.vertices) > 100:
            return False
        return self._rs_draw_solid(line, path.vertices, path)

    def _rs_draw_segment(self, line, points):
        """
        `_rs_draw_plain_line` for a line whose data has not been made a path
        yet, but is known to be the one or two *points*.
        """
        return line._drawstyle == 'default' and self._rs_draw_solid(line, points)

    def _rs_draw_solid(self, line, vertices, path=None):
        if ("draw_path" in self.__dict__  # (replaced, as while disabled)
                or line._marker and line._markersize > 0
                or line._path_effects or line._sketch is not None
                or line._clipon and line._clippath is not None):
            return False
        linestyle = line._linestyle
        if line._lineStyles[linestyle] == '_draw_nothing':
            return True
        offset, dashes = line._dash_pattern
        if dashes is not None or linestyle != '-':
            return False
        transform = line.get_transform()
        if not transform.is_affine:
            return False
        if len(vertices) > 1:  # (else there is nothing to stroke)
            d = {
                "linewidth": float(line._linewidth),
                "alpha": 1.0,
                "forced_alpha": False,
                "rgb": tuple(map(float, to_rgba(line._color, line._alpha))),
                "antialiased": bool(line._antialiased),
                "capstyle": line._solidcapstyle.name,
                "joinstyle": line._solidjoinstyle.name,
                "dashes": (0.0 if offset is None else float(offset), None),
                "snap": line.get_snap(),
            }
            if line._clipon and line.clipbox is not None:
                (x0, y0), (x1, y1) = line.clipbox.get_points().tolist()
                d["cliprect"] = (x0, y0, x1, y1)
            matrix = np.ascontiguousarray(_affine_matrix(transform), dtype=float)
            if path is None:
                self._renderer.draw_path(
                    d, np.array(vertices, dtype=float), None, False, 1 / 9, matrix, None)
            else:
                self._renderer.draw_path(
                    d, _vertices(path), _codes(path), bool(path.should_simplify),
                    float(path.simplify_threshold), matrix, None)
        return True

    def _rs_plain_gc(self, patch, linewidth):
        """
        The properties of the graphics context for a patch with a solid edge
        and no hatch; None for others.
        """
        if ("draw_path" in self.__dict__
                or patch._hatch or patch._gapcolor is not None
                or patch.get_path_effects()
                or patch.get_sketch_params() is not None
                or patch._clipon and patch._clippath is not None):
            return None
        offset, dashes = patch._dash_pattern if linewidth > 0 else (0, None)
        if dashes is not None:
            return None
        alpha = patch._alpha
        rgb = patch._edgecolor
        if alpha is not None:
            rgb = (*rgb[:3], alpha)
        d = {
            "linewidth": float(linewidth),
            "alpha": 1.0 if alpha is None else float(alpha),
            "forced_alpha": alpha is not None,
            "rgb": tuple(map(float, rgb)),
            "antialiased": bool(patch._antialiased),
            "capstyle": patch._capstyle.name,
            "joinstyle": patch._joinstyle.name,
            "dashes": (0.0 if offset is None else float(offset), None),
            "snap": patch.get_snap(),
        }
        if patch._clipon and patch.clipbox is not None:
            (x0, y0), (x1, y1) = patch.clipbox.get_points().tolist()
            d["cliprect"] = (x0, y0, x1, y1)
        return d

    def _rs_draw_plain_patch(self, patch, linewidth, draw_path_args_list):
        """
        Draw the paths `.Patch._draw_paths_with_artist_properties` is given,
        for a patch with a solid edge and no hatch: the same as with a
        graphics context.  Returns False, drawing nothing, for others.
        """
        if any(len(path.vertices) > 100 for path, *_ in draw_path_args_list):
            return False
        d = self._rs_plain_gc(patch, linewidth)
        if d is None:
            return False
        for path, transform, face in draw_path_args_list:
            self._renderer.draw_path(
                d, _vertices(path), _codes(path), bool(path.should_simplify),
                float(path.simplify_threshold), _matrix(transform), _face(face))
        return True

    def _rs_draw_arrows(self, patch, linewidth, points, transform, style, face):
        """
        Draw arrows like the `.FancyArrowPatch` *patch*, as this does one after
        the other: from the first to the second point of each row of *points*,
        in the coordinates of *transform*, of the *style* that
        ``_rs_plain_style`` returns.  Returns False, drawing nothing, if the
        Rust core can't.
        """
        d = self._rs_plain_gc(patch, linewidth)
        return d is not None and self._renderer.draw_arrows(
            d, points, _matrix(transform), *style, _face(face))

    def draw_markers(self, gc, marker_path, marker_trans, path, trans, rgbFace=None):
        # docstring inherited
        self._renderer.draw_markers(
            _gc_dict(gc), _vertices(marker_path), _codes(marker_path), _matrix(marker_trans),
            _vertices(path), _codes(path), _matrix(trans), _face(rgbFace))

    _rs_packed_segments = True

    def draw_path_collection(self, gc, master_transform, paths, all_transforms,
                             offsets, offset_trans, facecolors, edgecolors,
                             linewidths, linestyles, antialiaseds, urls,
                             offset_position, *, hatchcolors=None):
        # docstring inherited
        if isinstance(paths, (list, tuple)) and not paths:
            # Nothing is drawn without paths (Collection.draw calls this way
            # to find out whether the renderer takes hatchcolors).
            return
        if (isinstance(all_transforms, np.ndarray) and all_transforms.ndim == 3
                and all_transforms.shape[1:] == (3, 3)
                and all_transforms.dtype != object):
            # (the matrices of a collection with sizes: no loop over them)
            transforms = np.ascontiguousarray(all_transforms, dtype=float)
        else:
            transforms = np.asarray(
                [_matrix(t) for t in all_transforms] if len(all_transforms) else
                np.zeros((0, 3, 3)), dtype=float).reshape(-1, 3, 3)
        offsets = np.ascontiguousarray(offsets, dtype=float).reshape(-1, 2) \
            if len(offsets) else np.zeros((0, 2))
        fc = np.ascontiguousarray(facecolors, dtype=float).reshape(-1, 4) \
            if len(facecolors) else np.zeros((0, 4))
        ec = np.ascontiguousarray(edgecolors, dtype=float).reshape(-1, 4) \
            if len(edgecolors) else np.zeros((0, 4))
        lw = np.ascontiguousarray(linewidths, dtype=float).ravel()
        dashes = [(0.0 if o is None else float(o),
                   None if d is None else [float(v) for v in d])
                  for o, d in linestyles]
        aa = np.ascontiguousarray(antialiaseds, dtype=np.uint8).ravel()
        hc = np.ascontiguousarray(hatchcolors, dtype=float).reshape(-1, 4) \
            if hatchcolors is not None and len(hatchcolors) else np.zeros((0, 4))
        if not (isinstance(paths, list)
                or isinstance(paths, np.ndarray) and paths.ndim == 3):
            paths = list(paths)
        # (the Rust renderer reads each Path's vertices and codes itself)
        self._renderer.draw_path_collection(
            _gc_dict(gc), _matrix(master_transform), paths,
            transforms, offsets, _matrix(offset_trans), fc, ec, lw, dashes, aa, hc)

    def _rs_draw_polygon_collections(self, gc, transform, polygons, counts,
                                     facecolors, edgecolors, linewidth,
                                     antialiased, figure_size):
        """
        Draw several collections of *counts* of the *polygons* (each closed by
        its first point again) with these colors, as `.Collection.draw` does.
        """
        self._renderer.draw_polygon_collections(
            _gc_dict(gc), _matrix(transform), np.ascontiguousarray(polygons), counts,
            facecolors, edgecolors, float(linewidth), bool(antialiased), figure_size)

    def draw_image(self, gc, x, y, im):
        # docstring inherited
        im = np.ascontiguousarray(im, dtype=np.uint8)
        self._renderer.draw_image(_gc_dict(gc), float(x), float(y), im)

    def draw_quad_mesh(self, gc, master_transform, meshWidth, meshHeight,
                       coordinates, offsets, offsetTrans, facecolors,
                       antialiased, edgecolors):
        # docstring inherited
        coordinates = np.ascontiguousarray(
            np.asarray(coordinates, dtype=float).reshape(
                meshHeight + 1, meshWidth + 1, 2))
        offsets = np.ascontiguousarray(offsets, dtype=float).reshape(-1, 2) \
            if len(offsets) else np.zeros((0, 2))
        fc = np.ascontiguousarray(facecolors, dtype=float).reshape(-1, 4) \
            if len(facecolors) else np.zeros((0, 4))
        if edgecolors is None:
            edgecolors = facecolors
        ec = np.ascontiguousarray(edgecolors, dtype=float).reshape(-1, 4) \
            if len(edgecolors) else np.zeros((0, 4))
        self._renderer.draw_quad_mesh(
            _gc_dict(gc), _matrix(master_transform), int(meshWidth),
            int(meshHeight), coordinates, offsets, _matrix(offsetTrans), fc,
            bool(antialiased), ec)

    def draw_gouraud_triangles(self, gc, triangles_array, colors_array,
                               transform):
        # docstring inherited
        self._renderer.draw_gouraud_triangles(
            _gc_dict(gc),
            np.ascontiguousarray(triangles_array, dtype=float).reshape(-1, 3, 2),
            np.ascontiguousarray(colors_array, dtype=float).reshape(-1, 3, 4),
            _matrix(transform))

    def _draw_text_glyphs_and_boxes(self, gc, x, y, angle, glyphs, boxes):
        self._renderer.draw_glyphs_and_boxes(
            _gc_dict(gc), float(x), float(y), float(angle),
            [(font.fname, int(getattr(font, "face_index", 0)), float(size),
              int(glyph_index), float(slant), float(extend), float(dx), float(dy))
             for font, size, glyph_index, slant, extend, dx, dy in glyphs],
            [tuple(map(float, b)) for b in boxes])

    def draw_mathtext(self, gc, x, y, s, prop, angle):
        """Draw mathtext using :mod:`matplotlib.mathtext`."""
        parse = self.mathtext_parser.parse(
            s, self.dpi, prop, antialiased=gc.get_antialiased())
        self._draw_text_glyphs_and_boxes(
            gc, x, y, angle,
            ((font, size, glyph_index, 0, 1, dx, dy)
             for font, size, _char, glyph_index, dx, dy in parse.glyphs),
            parse.rects)

    def draw_text(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
        # docstring inherited
        if ismath == "TeX":
            return self.draw_tex(gc, x, y, s, prop, angle, mtext=mtext)
        if ismath:
            return self.draw_mathtext(gc, x, y, s, prop, angle)
        self._renderer.draw_text(_gc_dict(gc), float(x), float(y), s,
                                 _fontprops(prop), float(angle), False)

    def get_text_width_height_descent(self, s, prop, ismath):
        # docstring inherited
        _api.check_in_list(["TeX", True, False], ismath=ismath)
        if ismath == "TeX":
            return super().get_text_width_height_descent(s, prop, ismath)

        if ismath:
            parse = self.mathtext_parser.parse(s, self.dpi, prop)
            return parse.width, parse.height, parse.depth

        whd = self._renderer.get_text_width_height_descent(s, _fontprops(prop), False)
        from .._foreign import warn_missing_glyphs
        warn_missing_glyphs()
        return whd

    def draw_tex(self, gc, x, y, s, prop, angle, *, mtext=None):
        raise NotImplementedError("matplotlib_rs does not support usetex yet")

    def get_canvas_width_height(self):
        # docstring inherited
        return self.width, self.height

    def _prepare_font(self, font_prop):
        """
        Get the `.FT2Font` for *font_prop*, clear its buffer, and set its size.
        """
        font = get_font(_fontManager._find_fonts_by_props(font_prop))
        font.clear()
        size = font_prop.get_size_in_points()
        font.set_size(size, self.dpi)
        return font

    def points_to_pixels(self, points):
        # docstring inherited
        return points * self.dpi / 72

    def buffer_rgba(self):
        return memoryview(self._renderer.buffer_rgba())

    def _encode_png(self, dpi, text, level, strategy):
        """The PNG file of the buffer, encoded in place (see `._png.encode`)."""
        return self._renderer.encode_png(
            (float(dpi[0]), float(dpi[1])), text, level, strategy)

    def tostring_argb(self):
        return np.asarray(self._renderer.buffer_rgba()).take([3, 0, 1, 2], axis=2).tobytes()

    def clear(self):
        self._renderer.clear()

    def option_image_nocomposite(self):
        # docstring inherited

        # It is generally faster to composite each image directly to
        # the Figure, and there's no file size benefit to compositing
        # with the Agg backend
        return True

    def option_scale_image(self):
        # docstring inherited
        return False

    def copy_from_bbox(self, bbox):
        r = np.asarray(bbox, dtype=float)
        if r.shape == (2, 2):
            (x1, y1), (x2, y2) = r
        elif r.shape == (4,):
            x1, y1, x2, y2 = r
        else:
            raise ValueError("Invalid bounding box")
        return self._renderer.copy_from_bbox(
            float(x1), float(y1), float(x2), float(y2))

    def restore_region(self, region, bbox=None, xy=None):
        """
        Restore the saved region. If bbox (instance of BboxBase, or
        its extents) is given, only the region specified by the bbox
        will be restored. *xy* (a pair of floats) optionally
        specifies the new position (the LLC of the original region,
        not the LLC of the bbox) where the region will be restored.

        >>> region = renderer.copy_from_bbox()
        >>> x1, y1, x2, y2 = region.get_extents()
        >>> renderer.restore_region(region, bbox=(x1+dx, y1, x2, y2),
        ...                         xy=(x1-dx, y1))

        """
        if bbox is not None or xy is not None:
            if bbox is None:
                x1, y1, x2, y2 = region.get_extents()
            elif isinstance(bbox, BboxBase):
                x1, y1, x2, y2 = bbox.extents
            else:
                x1, y1, x2, y2 = bbox

            if xy is None:
                ox, oy = x1, y1
            else:
                ox, oy = xy

            # The incoming data is float, but the _renderer type-checking wants
            # to see integers.
            self._renderer.restore_region(region, int(x1), int(y1),
                                          int(x2), int(y2), int(ox), int(oy))

        else:
            self._renderer.restore_region(region)

    def start_filter(self):
        """
        Start filtering. It simply creates a new canvas (the old one is saved).
        """
        self._filter_renderers.append(self._renderer)
        self._renderer = _mplrs.RendererAgg(int(self.width), int(self.height), self.dpi)

    def stop_filter(self, post_processing):
        """
        Save the current canvas as an image and apply post processing.
        """
        orig_img = np.asarray(self.buffer_rgba())
        slice_y, slice_x = cbook._get_nonzero_slices(orig_img[..., 3])
        cropped_img = orig_img[slice_y, slice_x]

        self._renderer = self._filter_renderers.pop()

        if cropped_img.size:
            img, ox, oy = post_processing(cropped_img / 255, self.dpi)
            gc = self.new_gc()
            if img.dtype.kind == 'f':
                img = np.asarray(img * 255., np.uint8)
            self.draw_image(
                gc, slice_x.start + ox, int(self.height) - slice_y.stop + oy,
                img[::-1])


# Where the artists come from that draw the same each time.
_REPEATED_ARTISTS = frozenset(f"matplotlib_rs.{name}" for name in (
    "collections", "contour", "image", "legend", "lines", "patches", "quiver",
    "table", "text", "axes._base_rs", "mpl_toolkits.mplot3d.art3d"))
_REPEATED_AXES = frozenset(f"matplotlib_rs.{name}" for name in (
    "axes._axes", "projections.geo", "projections.polar",
    "mpl_toolkits.mplot3d.axes3d"))


def _draws_repeat(fig):
    """Whether *fig* only has artists that draw the same each time."""
    if fig.subfigs:
        return False
    lists = [fig.artists, fig.lines, fig.patches, fig.texts, fig.images, fig.legends]
    axes = [*fig._localaxes]
    while axes:
        ax = axes.pop()
        if type(ax).__module__ not in _REPEATED_AXES:
            return False
        lists.append(list.__iter__(ax._children))  # (not making pending ones)
        if ax.legend_ is not None:
            lists.append([ax.legend_])
        axes += ax.child_axes
    return all(type(a).__module__ in _REPEATED_ARTISTS for a in chain(*lists))


class FigureCanvasAgg(FigureCanvasBase):
    # docstring inherited

    _lastKey = None  # Overwritten per-instance on the first draw.

    def copy_from_bbox(self, bbox):
        renderer = self.get_renderer()
        return renderer.copy_from_bbox(bbox)

    def restore_region(self, region, bbox=None, xy=None):
        renderer = self.get_renderer()
        return renderer.restore_region(region, bbox, xy)

    _redraw_cache = os.environ.get("MPLRS_REDRAW_CACHE") == "1"
    _frame_revision = None

    def _current_frame(self):
        target = self.renderer._renderer
        return (target, target._revision, getattr(self.figure, "_rs_draw_count", 0))

    def set_redraw_cache(self, enabled=True):
        """Reuse the last Agg frame on unchanged draws of static figures.

        Opt in only when artist changes propagate to Figure.stale. After
        modifying arrays in place, changing rcParams, or changing external
        state used by an artist, set figure.stale = True before drawing.
        Saving, active layout engines and draw_event listeners always
        trigger normal drawing.
        Disable this for artists that need to run code on every draw.
        """
        self._redraw_cache = bool(enabled)
        self._frame_revision = None

    # What `draw` drew last on this canvas (see `_shows_figure`).
    _drawn = None

    def _what_is_drawn(self):
        fig = self.figure
        return (*self._current_frame(), self.get_width_height(physical=True),
                fig.dpi, fig.get_facecolor(), fig.get_edgecolor())

    def _shows_figure(self):
        """
        Whether another draw would only repeat the last one, given that
        nothing but the figure's size, dpi and colors can have changed since:
        so after `.Figure.savefig` drew the figure on this canvas as it is.
        This is only said of figures of common artists: others may be drawn
        differently the second time, or do something else on every draw.
        """
        fig = self.figure
        return (self._drawn is not None
                and type(self) is FigureCanvasAgg and fig.canvas is self
                and type(fig).draw is mpl.figure.Figure.draw
                and fig.get_layout_engine() is None
                and not self.callbacks.callbacks.get("draw_event")
                # (animated artists are only drawn when saving)
                and not artist.Artist._any_animated
                and self._drawn == self._what_is_drawn()
                and _draws_repeat(fig))

    def draw(self):
        # docstring inherited
        self._drawn = None
        cacheable = (self._redraw_cache and not self.is_saving()
                     and self.figure.canvas is self
                     and self.figure.get_layout_engine() is None
                     and not self.callbacks.callbacks.get("draw_event"))
        # Size and DPI setters mark the figure stale. Check before computing
        # pixel dimensions, which itself requires a transform on each draw.
        if (cacheable and self._frame_revision is not None
                and not self.figure.stale and not self.renderer._rs_disabled
                and self._frame_revision == self._current_frame()):
            return super().draw()

        # Invalidate before clearing, including when a draw raises.
        self._frame_revision = None
        self.renderer = self.get_renderer()
        self.renderer.clear()
        with (self.toolbar._wait_cursor_for_draw_cm() if self.toolbar
              else nullcontext()):
            self.figure.draw(self.renderer)
            if cacheable and not self.figure.stale and not self.renderer._rs_disabled:
                self._frame_revision = self._current_frame()
            self._drawn = self._what_is_drawn()
            # A GUI class may be need to update a window using this draw, so
            # don't forget to call the superclass.
            super().draw()

    def get_renderer(self):
        w, h = self.get_width_height(physical=True)
        key = w, h, self.figure.dpi
        reuse_renderer = (self._lastKey == key)
        if not reuse_renderer:
            self._frame_revision = None
            self.renderer = RendererAgg(w, h, self.figure.dpi)
            self._lastKey = key
        return self.renderer

    def tostring_argb(self):
        return self.renderer.tostring_argb()

    def buffer_rgba(self):
        return self.renderer.buffer_rgba()

    def print_raw(self, filename_or_obj, *, metadata=None):
        if metadata is not None:
            raise ValueError("metadata not supported for raw/rgba")
        FigureCanvasAgg.draw(self)
        renderer = self.get_renderer()
        with cbook.open_file_cm(filename_or_obj, "wb") as fh:
            fh.write(renderer.buffer_rgba())

    print_rgba = print_raw

    def _print_pil(self, filename_or_obj, fmt, pil_kwargs, metadata=None):
        FigureCanvasAgg.draw(self)
        mpl.image.imsave(
            filename_or_obj, self.buffer_rgba(), format=fmt, origin="upper",
            dpi=self.figure.dpi, metadata=metadata, pil_kwargs=pil_kwargs)

    def print_png(self, filename_or_obj, *, metadata=None, pil_kwargs=None):
        """
        Write the figure to a PNG file.

        Parameters
        ----------
        filename_or_obj : str or path-like or file-like
            The file to write to.

        metadata : dict, optional
            Metadata in the PNG file as key-value pairs of bytes or latin-1
            encodable strings.  According to the PNG specification, keys must
            be shorter than 79 chars.  The default ``"Software"`` key can be
            removed by setting it to None.

        pil_kwargs : dict, optional
            Keyword arguments with the meaning of `PIL.Image.Image.save`'s;
            see `matplotlib_rs._imageio` for the supported ones (``pnginfo``
            may be a Pillow ``PngInfo``).

        Notes
        -----
        The pixels are encoded by the Rust core in place, on several threads,
        at zlib level 6 by default (as Pillow); Pillow is not used.
        """
        options = _png.native_options(pil_kwargs)
        if options is None:
            return self._print_pil(filename_or_obj, "png", pil_kwargs, metadata)
        level, strategy, dpi = options
        FigureCanvasAgg.draw(self)
        text = _png.text_chunks({
            "Software": f"Matplotlib version{mpl.__version__}, https://matplotlib.org/",
            **(metadata or {})})
        if dpi is None:
            dpi = (self.figure.dpi, self.figure.dpi)
        data = self.renderer._encode_png(dpi, text, level, strategy)
        _png.write_bytes(filename_or_obj, data)

    def print_to_buffer(self):
        FigureCanvasAgg.draw(self)
        renderer = self.get_renderer()
        return (bytes(renderer.buffer_rgba()),
                (int(renderer.width), int(renderer.height)))

    def print_gif(self, filename_or_obj, *, metadata=None, pil_kwargs=None):
        self._print_pil(filename_or_obj, "gif", pil_kwargs, metadata)

    def print_jpg(self, filename_or_obj, *, metadata=None, pil_kwargs=None):
        # savefig() has already applied savefig.facecolor; we now set it to
        # white to make imsave() blend semi-transparent figures against an
        # assumed white background.
        with mpl.rc_context({"savefig.facecolor": "white"}):
            self._print_pil(filename_or_obj, "jpeg", pil_kwargs, metadata)

    print_jpeg = print_jpg

    def print_tif(self, filename_or_obj, *, metadata=None, pil_kwargs=None):
        self._print_pil(filename_or_obj, "tiff", pil_kwargs, metadata)

    print_tiff = print_tif

    def print_webp(self, filename_or_obj, *, metadata=None, pil_kwargs=None):
        self._print_pil(filename_or_obj, "webp", pil_kwargs, metadata)

    def print_avif(self, filename_or_obj, *, metadata=None, pil_kwargs=None):
        self._print_pil(filename_or_obj, "avif", pil_kwargs, metadata)


@_Backend.export
class _BackendAgg(_Backend):
    backend_version = 'v2.2'
    FigureCanvas = FigureCanvasAgg
    FigureManager = FigureManagerBase
