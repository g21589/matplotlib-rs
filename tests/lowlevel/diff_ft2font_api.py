"""Differential test of matplotlib_rs.ft2font.FT2Font against matplotlib's
FT2Font: face properties, SFNT tables and names, glyph names, glyph
metrics (scaled and NO_SCALE), outlines (get_path) and _layout."""
import os
import sys

import numpy as np
import matplotlib.font_manager as fm
from matplotlib import ft2font as mft

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from matplotlib_rs import ft2font as rft  # noqa: E402

FONTDIR = os.path.join(os.path.dirname(mft.__file__), "mpl-data", "fonts", "ttf")

PROPS = ["family_name", "style_name", "postscript_name", "num_glyphs", "units_per_EM",
         "bbox", "ascender", "descender", "height", "max_advance_width",
         "max_advance_height", "underline_position", "underline_thickness",
         "num_charmaps", "scalable", "num_fixed_sizes"]
TABLES = ["head", "maxp", "OS/2", "hhea", "vhea", "post", "pclt"]
STRINGS = ["Hello World", "AVATAR fi ffl", "0.25 −1e6", "ÅÉÎ ñ"]


def glyph_tuple(g):
    return (g.width, g.height, g.horiBearingX, g.horiBearingY, g.horiAdvance,
            g.linearHoriAdvance, tuple(g.bbox))


def main():
    rng = np.random.default_rng(2)
    nfail = 0
    paths = sorted({f.fname for f in fm.fontManager.ttflist if not f.fname.endswith(".ttc")})
    kinds = {}  # kind of difference -> {font: count}

    def fail(msg):
        nonlocal nfail
        nfail += 1
        if nfail < 30:
            print(msg)
        font, what = msg.split(": ", 1)
        kind = what.split()[0]
        kinds.setdefault(kind, {}).setdefault(font, 0)
        kinds[kind][font] += 1

    for path in paths:
        m = mft.FT2Font(path)
        r = rft.FT2Font(path)
        name = os.path.basename(path)
        for p in PROPS:
            if getattr(m, p) != getattr(r, p):
                fail(f"{name}: {p} mpl={getattr(m, p)!r} rs={getattr(r, p)!r}")
        if m.face_flags.value != r.face_flags.value or m.style_flags.value != r.style_flags.value:
            fail(f"{name}: flags mpl={m.face_flags!r} {m.style_flags!r} rs={r.face_flags!r} {r.style_flags!r}")
        for t in TABLES:
            if m.get_sfnt_table(t) != r.get_sfnt_table(t):
                fail(f"{name}: table {t}\n  mpl={m.get_sfnt_table(t)}\n  rs ={r.get_sfnt_table(t)}")
        if m.get_sfnt() != r.get_sfnt():
            fail(f"{name}: get_sfnt differs")
        if m.get_charmap() != r.get_charmap():
            fail(f"{name}: get_charmap differs")
        gids = rng.choice(m.num_glyphs, min(m.num_glyphs, 60), replace=False)
        for gid in map(int, gids):
            if m.get_glyph_name(gid) != r.get_glyph_name(gid):
                fail(f"{name}: glyph name {gid} mpl={m.get_glyph_name(gid)!r} rs={r.get_glyph_name(gid)!r}")
            for flags in [mft.LoadFlags.NO_SCALE, mft.LoadFlags.NO_HINTING]:
                m.set_size(12.5, 100)
                r.set_size(12.5, 100)
                gm = m.load_glyph(gid, flags)
                gr = r.load_glyph(gid, rft.LoadFlags(flags.value))
                if glyph_tuple(gm) != glyph_tuple(gr):
                    fail(f"{name}: glyph {gid} {flags!r} mpl={glyph_tuple(gm)} rs={glyph_tuple(gr)}")
                vm, cm = m.get_path()
                vr, cr = r.get_path()
                if not (np.array_equal(vm, vr) and np.array_equal(cm, cr)):
                    fail(f"{name}: path {gid} {flags!r}")
        m.set_size(10, 72)
        r.set_size(10, 72)
        for s in STRINGS:
            lm = [(it.char, it.glyph_index, it.x, it.y, it.prev_kern)
                  for it in m._layout(s, mft.LoadFlags.NO_HINTING)]
            lr = [(it.char, it.glyph_index, it.x, it.y, it.prev_kern)
                  for it in r._layout(s, rft.LoadFlags.NO_HINTING)]
            if lm != lr:
                fail(f"{name}: _layout {s!r}\n  mpl={lm}\n  rs ={lr}")
    nfail += postscript_name_cases()
    for kind, fonts in sorted(kinds.items()):
        print(f"  {kind}: {sum(fonts.values())} in {len(fonts)} fonts: "
              + ", ".join(f"{f} ({n})" for f, n in sorted(fonts.items())))
    print(f"ft2font api diff: {nfail} failures over {len(paths)} fonts")
    return nfail


def postscript_name_cases():
    """postscript_name of DejaVu Sans with edited name tables (FreeType's
    sfnt_get_ps_name: platforms, encodings, languages, invalid characters)."""
    import tempfile
    from fontTools.ttLib import TTFont
    from fontTools.ttLib.tables._n_a_m_e import NameRecord

    def rec(pid, eid, lid, s):
        r = NameRecord()
        r.platformID, r.platEncID, r.langID, r.nameID, r.string = pid, eid, lid, 6, s
        return r

    cases = {
        "none": [],
        "windows symbol": [rec(3, 0, 0x409, "Sym-Name")],
        "windows full unicode": [rec(3, 10, 0x409, "Enc10-Name")],
        "invalid characters": [rec(3, 1, 0x409, "Has Space (x)/[y]")],
        "non-ascii": [rec(3, 1, 0x409, "Ab\u00e9c\u4e2dd")],
        "windows all invalid": [rec(3, 1, 0x409, "  "), rec(1, 0, 0, "Mac-Name")],
        "windows empty": [rec(3, 1, 0x409, ""), rec(1, 0, 0, "MacAfterEmpty")],
        "two us english": [rec(3, 1, 0x409, "First"), rec(3, 1, 0x409, "Second")],
        "other languages": [rec(3, 1, 0x404, "Lang404"), rec(3, 1, 0x411, "Lang411")],
        "us english later": [rec(3, 1, 0x404, "Lang404"), rec(3, 1, 0x409, "US")],
        "mac languages": [rec(1, 0, 11, "MacJa"), rec(1, 0, 12, "MacOther")],
        "unicode platform": [rec(0, 3, 0, "UniOnly")],
    }
    src = os.path.join(FONTDIR, "DejaVuSans.ttf")
    nfail = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (case, records) in enumerate(cases.items()):
            font = TTFont(src)
            font["name"].names = [r for r in font["name"].names if r.nameID != 6] + records
            path = os.path.join(tmp, f"{i}.ttf")
            font.save(path)
            m, r = mft.FT2Font(path).postscript_name, rft.FT2Font(path).postscript_name
            if m != r:
                nfail += 1
                print(f"postscript_name, {case}: mpl={m!r} rs={r!r}")
    print(f"postscript_name: {len(cases)} edited name tables, {nfail} failures")
    return nfail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
