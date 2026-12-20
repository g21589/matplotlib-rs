"""Fixed-layout PNG reports for large collections of box statistics.

Use :meth:`Axes.bxp` for editable artists or other layouts.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .gridspec import GridSpec

__all__ = ["render", "Unsupported"]


class Unsupported(ValueError):
    """The supplied data cannot be represented by the fixed report layout."""


_STATS = ("whishi", "q3", "med", "q1", "whislo")
_LIMITS = ("upper_band", "lower_band", "upper_spec", "lower_spec", "upper_monitor", "lower_monitor")

# GridSpec boundaries in display pixels. Rounding here can move a snapped
# boundary, tick or median by a pixel.
W, H, DPI = 1600, 400, 80.0
_grid = GridSpec(
    1, 2, width_ratios=[37, 3], left=0.04, right=0.99, top=0.95, bottom=0.38, wspace=0.035, hspace=0
)
_bottom, _top, _left, _right = _grid.get_grid_positions(None)
X0, R0 = map(float, _left * W)
X1, R1 = map(float, _right * W)
Y0, Y1 = float(_bottom[0] * H), float(_top[0] * H)
DY = Y1 - Y0


@dataclass(slots=True)
class _Report:
    stats: tuple
    colors: np.ndarray
    left: tuple
    right: tuple
    spans: tuple
    right_spans: list
    sections: dict
    left_ticks: list
    right_ticks: list
    points: np.ndarray
    limits: tuple
    groups: np.ndarray
    sample_groups: np.ndarray
    box_paths: tuple | None
    sample_paths: tuple | None
    legend: tuple


def _vector(data, name):
    try:
        a = np.asarray(data[name], dtype=float)
    except KeyError as exc:
        raise ValueError(f"Missing column {name!r}") from exc
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise Unsupported(f"{name!r} must be a nonempty vector of finite values")
    return a


def _column(value, n, name, dtype=None):
    a = np.asarray(value, dtype=dtype)
    if a.ndim == 0:
        return np.broadcast_to(a, n)
    if a.shape != (n,):
        raise ValueError(f"{name!r} must be a scalar or a vector of length {n}")
    return a


def _values(a):
    """Inspect a broadcast scalar just once for limits and validity."""
    return a[:1] if a.strides == (0,) else a


def _changes(a):
    if a.strides == (0,):
        return np.empty(0, dtype=np.intp)
    return np.flatnonzero(a[1:] != a[:-1]) + 1


def _runs(n, *fields):
    edges = [_changes(v) for v in fields]
    mid = np.unique(np.concatenate(edges)) if len(edges) > 1 else edges[0]
    cuts = np.concatenate(([0], mid, [n]))
    return zip(cuts[:-1], cuts[1:])


def _spans(n, *fields):
    # Paint in first-seen order even when one key has several disjoint runs.
    spans = {}
    for a, b in _runs(n, *fields):
        key = fields[0][a] if len(fields) == 1 else tuple(c[a] for c in fields)
        spans.setdefault(key, []).append((int(a), int(b)))
    return [(key, a, b) for key, runs in spans.items() for a, b in runs]


@lru_cache(maxsize=256)
def _indices(n, samples):
    if not samples and n <= 30:
        return range(1, n + 1)
    stop, count = (n - 1, min(3, n)) if samples else (n, min(30, n // 4))
    if count == 1:
        return (0,)
    step = stop / (count - 1)
    return (*[int(i * step) for i in range(0 if samples else 1, count - 1)], stop)


def _ticks(n, labels, samples=False):
    if labels is None:
        return [(i, str(i)) for i in _indices(n, samples)]
    if not callable(labels):
        labels = _column(labels, n, "label").__getitem__
    return [(i, str(labels(i if samples else i - 1))) for i in _indices(n, samples)]


def _lines(data, n, x0, arrays):
    """Collapse horizontal lines. Preserve every point of variable or broken paths."""
    fields = data.get("series", 0)
    if not isinstance(fields, tuple) or not fields or np.ndim(fields[0]) == 0:
        fields = (fields,)
    keys = [_column(c, n, "series") for c in fields]
    groups = {}
    for a, b in _runs(n, *keys):
        groups.setdefault(tuple(k[a] for k in keys), []).append((a, b))
    # Sorting also determines the overpainting order of coincident lines.
    order = [groups[k] for k in sorted(groups)]
    if all(len(runs) == 1 for runs in order):
        first, last = np.array([runs[0] for runs in order]).T
        # A missing column contributes no path. A gap within a line, on
        # the other hand, must be passed to Agg without bridging the gap.
        if all(
            a.strides == (0,)
            or np.isnan(a).all()
            or (np.isfinite(a).all() and np.isin(_changes(a), first).all())
            for a in arrays
        ):
            levels = np.column_stack(
                (first + x0, last - 1 + x0, last - first, *(a[first] for a in arrays))
            )
            return levels, None
    paths = []
    for runs in order:
        idx = np.concatenate([np.arange(a, b) for a, b in runs])
        x = idx.astype(float) + x0
        paths.append(tuple(np.column_stack((x, a[idx])) for a in arrays))
    return np.empty((0, 9)), tuple(paths)


def _low(*arrays):
    return min(
        (np.nanmin(a) for a in map(_values, arrays) if not np.isnan(a).all()), default=np.inf
    )


def _high(*arrays):
    return max(
        (np.nanmax(a) for a in map(_values, arrays) if not np.isnan(a).all()), default=-np.inf
    )


def _limits(lo, hi):
    rad = (hi - lo) * 0.5 * 1.05
    mid = (hi + lo) * 0.5
    a, b = mid - rad, mid + rad
    if not (np.isfinite(a) and np.isfinite(b) and b - a > 1e-8):
        raise Unsupported("degenerate y limits")
    return a, b


def _prepare(boxes, observations):
    stats = tuple(_vector(boxes, k) for k in _STATS)
    n = len(stats[0])
    if any(len(a) != n for a in stats):
        raise ValueError("All box statistics must have the same length")
    if any(np.any(a < b) for a, b in zip(stats, stats[1:])):
        raise Unsupported("Expected whislo <= q1 <= med <= q3 <= whishi")
    colors = _column(boxes.get("color", 0), n, "color")
    if colors.dtype.kind not in "iu" or colors.min() < 0 or colors.max() >= 10:
        raise ValueError("color must contain integer tab10 indices between 0 and 9")
    colors = np.ascontiguousarray(colors, dtype=np.uint8)
    blocks = _column(boxes.get("block", 0), n, "block")
    segments = _column(boxes.get("segment", 0), n, "segment")
    sections = _column(boxes.get("section", ""), n, "section")
    highlights = _column(boxes.get("highlight", False), n, "highlight", bool)
    spans = _spans(n, blocks, segments)
    titles = _spans(n, sections)
    if not all(isinstance(key, str) for key, _, _ in titles):
        raise ValueError("section labels must be strings")
    bg = {key: i % 2 for i, (key, _, _) in enumerate(titles)}
    shaded = [(a, b) for a, b in _runs(n, highlights) if highlights[a]]

    vals = _vector(observations, "value")
    m = len(vals)
    sample_sections = _column(observations.get("section", ""), m, "section")
    bands = tuple(_column(boxes.get(k, np.nan), n, k, float) for k in _LIMITS)
    sample_bands = tuple(
        _column(observations.get(k, a[0]), m, k, float) for k, a in zip(_LIMITS, bands)
    )
    if any(np.isinf(_values(a)).any() for a in bands + sample_bands):
        raise ValueError("Line values must be finite or NaN")
    groups, box_paths = _lines(boxes, n, 0.5, bands)
    sample_groups, sample_paths = _lines(observations, m, 0.0, sample_bands)
    lo = _low(stats[4], bands[1], vals)
    hi = _high(stats[0], bands[0], vals)
    limits = (
        _limits(lo, hi),
        _limits(min(lo, _low(bands[3], bands[5])), max(hi, _high(bands[2], bands[4]))),
    )
    left = ((X1 - X0) * (1.0 / n), X0 + (X1 - X0) * (-0.5 / n))
    right = ((R1 - R0) * (1.0 / m), R0 + (R1 - R0) * (0.5 / m))
    return _Report(
        stats,
        colors,
        left,
        right,
        (spans, titles, shaded),
        _spans(m, sample_sections),
        bg,
        _ticks(n, boxes.get("label")),
        _ticks(m, observations.get("label"), True),
        vals,
        limits,
        groups,
        sample_groups,
        box_paths,
        sample_paths,
        tuple(
            name
            for name, start in (("SL", 2), ("ML", 4))
            if any(k in boxes or k in observations for k in _LIMITS[start : start + 2])
        ),
    )


def render(boxes, observations, *, png="exact"):
    """Render two 1600 x 400 PNGs from mappings of columns in display order.

    *boxes* contains equal-length, finite vectors of precomputed ``whislo``,
    ``q1``, ``med``, ``q3``, ``whishi``. *observations* contains a finite
    ``value`` vector plotted as points on the right. Both panels use the
    same y axis. Both inputs must contain at least one item.

    Optional columns can also be scalars. ``color`` selects a tab10 index
    (0..9), ``block`` and ``segment`` outline runs of boxes, ``highlight``
    shades boxes. In either mapping, ``section`` sets the background group
    and ``label`` supplies tick text or a callable of the zero-based row index.

    Each mapping can specify ``upper_band``, ``lower_band``, ``upper_spec``,
    ``lower_spec``, ``upper_monitor`` and ``lower_monitor``. Missing lines
    in *observations* inherit the first value in *boxes*. Use NaN for gaps.
    ``series`` is a grouping vector or a tuple of vectors for these lines.
    Line groups are drawn in sorted key order. The box limits set the y range
    together with the whiskers and observations. Right-panel lines are clipped
    to this range.

    Return a dict of PNG bytes under ``chart_without_spec`` (bands only)
    and ``chart_with_spec`` (also specification and monitoring limits).
    ``png="fast"`` reduces compression without changing pixels. The default
    uses the same compression as savefig. Layout, fonts and colors are fixed.
    ``Unsupported`` signals a range or text requiring the full Axes API.
    """
    if png not in ("exact", "fast"):
        raise ValueError("png must be 'exact' or 'fast'")
    from . import _bxp_report

    return _bxp_report.render(_prepare(boxes, observations), 6 if png == "exact" else 1)
