"""Mirror rcParams into the Rust rc store (typed values)."""
from enum import Enum
import re
import sys

from . import _mplrs

_SPECIAL_STR = {"auto", "inherit", "none", "edge", "face", "fill", "round", "None"}
_CN = re.compile(r"\AC[0-9]+\Z")


def _is_colorkey(k):
    return "color" in k


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def convert(key, v):
    """Return (kind, value) for the Rust store, or None to skip."""
    if isinstance(v, Enum):
        v = v.value
    if key == "axes.prop_cycle":
        from .colors import to_rgba
        try:
            cols = v.by_key().get("color", [])
        except Exception:
            cols = []
        return ("colorlist", [tuple(map(float, to_rgba(c))) for c in cols])
    if isinstance(v, bool):
        return ("bool", v)
    if _is_num(v):
        return ("num", float(v))
    if v is None:
        return ("none", None)
    if isinstance(v, str):
        if _is_colorkey(key) and v not in _SPECIAL_STR:
            from .colors import to_rgba
            try:
                return ("color", tuple(map(float, to_rgba(v))))
            except (ValueError, TypeError, KeyError):
                pass
        return ("str", v)
    if isinstance(v, (list, tuple)):
        if _is_colorkey(key) and len(v) in (3, 4) and all(_is_num(x) for x in v):
            return ("color", tuple(float(x) for x in v))
        if all(_is_num(x) for x in v):
            return ("numlist", [float(x) for x in v])
        if all(isinstance(x, str) for x in v):
            return ("strlist", list(v))
        return None
    return None


# the colours of the property cycle last given to the Rust store
_cycle = None


def _cycle_pushed(colors):
    """The Rust store has the colours *colors* of the property cycle: when
    they change, the artists with colours of the cycle ("CN") are synced
    again (`artist._rs_cycle_changed`)."""
    global _cycle
    if colors == _cycle:
        return
    changed = _cycle is not None
    _cycle = colors
    artist = sys.modules.get(__package__ + ".artist")
    if changed and artist is not None:
        artist._rs_cycle_changed()


# the keys of colours in rcParams, and the number of all its keys then
_kept_colorkeys = 0, []


def _colorkeys(rc):
    global _kept_colorkeys
    if _kept_colorkeys[0] != len(rc):
        _kept_colorkeys = len(rc), [k for k in dict.keys(rc) if _is_colorkey(k)]
    return _kept_colorkeys[1]


def push(key, val):
    if key == "path.effects":
        # (Python objects: kept apart from the typed values)
        _mplrs.set_rc_path_effects(val)
        return
    c = convert(key, val)
    if c is not None:
        _mplrs.rc_set({key: c})
    if key == "axes.prop_cycle":
        if c is not None:
            _cycle_pushed(c[1])
        # colours given as "CN" depend on the property cycle
        from . import rcParams
        upd = {}
        for k in _colorkeys(rcParams):
            raw = dict.__getitem__(rcParams, k)
            if isinstance(raw, str) and raw[:1] == "C" and _CN.match(raw):
                cc = convert(k, raw)
                if cc is not None:
                    upd[k] = cc
        if upd:
            _mplrs.rc_set(upd)


def push_all(rc):
    out = {}
    pc = rc._get("axes.prop_cycle") if "axes.prop_cycle" in rc else None
    if pc is not None:
        out["axes.prop_cycle"] = convert("axes.prop_cycle", pc)
        _mplrs.rc_set({"axes.prop_cycle": out["axes.prop_cycle"]})
        _cycle_pushed(out["axes.prop_cycle"][1])
    for k in rc.keys():
        c = convert(k, rc._get(k))
        if c is not None:
            out[k] = c
    _mplrs.rc_set(out)
    if "path.effects" in rc:
        _mplrs.set_rc_path_effects(rc._get("path.effects"))
