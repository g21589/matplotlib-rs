"""Differential test of embedded bitmap strikes (EBLC/EBDT) in
matplotlib_rs.ft2font.FT2Font against matplotlib's FT2Font (FreeType):
DejaVu Sans with strikes added in every index and image format (1-bit and
8-bit, compound glyphs, glyphs FreeType falls back to the outline for);
num_fixed_sizes and flags, load_glyph metrics and paths, set_text extents
and _layout at sizes around the strikes'."""
import copy
import os
import sys
import tempfile

import numpy as np
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import E_B_D_T_ as EBDT, E_B_L_C_ as EBLC
from fontTools.ttLib.tables.BitmapGlyphMetrics import BigGlyphMetrics, SmallGlyphMetrics
from matplotlib import ft2font as mft

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from matplotlib_rs import ft2font as rft  # noqa: E402

SRC = os.path.join(os.path.dirname(mft.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
# (index format, image format) of the simple glyphs' subtables
FORMATS = [(1, 1), (1, 2), (1, 6), (1, 7), (3, 1), (3, 2), (3, 6), (3, 7), (4, 1), (4, 2), (4, 6),
           (4, 7), (2, 5), (5, 5)]


def big_metrics(rng, ppem):
    m = BigGlyphMetrics()
    m.width, m.height = int(rng.integers(1, ppem)), int(rng.integers(1, ppem + 2))
    m.horiBearingX, m.horiBearingY = int(rng.integers(-2, 3)), int(rng.integers(-3, ppem))
    m.horiAdvance = int(rng.integers(m.width, m.width + 3))
    m.vertBearingX, m.vertBearingY, m.vertAdvance = 0, 0, m.height
    return m


def small_metrics(m):
    s = SmallGlyphMetrics()
    s.height, s.width, s.BearingX, s.BearingY, s.Advance = (
        m.height, m.width, m.horiBearingX, m.horiBearingY, m.horiAdvance)
    return s


def line_metrics(ppem):
    lm = EBLC.SbitLineMetrics()
    for k in ("ascender", "descender", "widthMax", "caretSlopeNumerator", "caretSlopeDenominator",
              "caretOffset", "minOriginSB", "minAdvanceSB", "maxBeforeBL", "minAfterBL", "pad1", "pad2"):
        setattr(lm, k, 0)
    lm.ascender, lm.descender, lm.widthMax = ppem, -ppem // 4, ppem
    return lm


def runs(gids):
    out = [[gids[0]]]
    for g in gids[1:]:
        if g == out[-1][-1] + 1:
            out[-1].append(g)
        else:
            out.append([g])
    return out


def build(path, index_fmt, image_fmt, seed):
    """DejaVu Sans with strikes at 12 (1-bit) and 16 ppem (8-bit) whose
    simple glyphs use (index_fmt, image_fmt), plus compound glyphs (image
    formats 8 and 9: components at good and bad offsets, missing ones) and
    a glyph whose image data is truncated."""
    rng = np.random.default_rng(seed)
    font = TTFont(SRC)
    order = font.getGlyphOrder()
    cmap = font.getBestCmap()
    simple = [cmap[ord(c)] for c in CHARS[:40]]
    eblc, ebdt = newTable("EBLC"), newTable("EBDT")
    eblc.version = ebdt.version = 2.0
    eblc.strikes, ebdt.strikeData = [], []
    for ppem, depth in ((12, 1), (16, 8)):
        strike, data = EBLC.Strike(), {}
        bst = strike.bitmapSizeTable = EBLC.BitmapSizeTable()
        bst.colorRef, bst.hori, bst.vert = 0, line_metrics(ppem), line_metrics(ppem)
        bst.ppemX = bst.ppemY = ppem
        bst.bitDepth, bst.flags = depth, 1
        glyphs = {}
        shared = big_metrics(rng, ppem)  # (formats 2 and 5: one metrics for all)
        for name in simple:
            m = copy.copy(shared) if index_fmt in (2, 5) else big_metrics(rng, ppem)
            rows = [bytes(rng.integers(0, 256, (m.width * depth + 7) // 8, dtype=np.uint8))
                    for _ in range(m.height)]
            glyphs[font.getGlyphID(name)] = (name, rows, m)
        cls = getattr(EBDT, f"ebdt_bitmap_format_{image_fmt}")
        tables = []
        for gs in (runs(sorted(glyphs)) if index_fmt in (1, 2, 3) else [sorted(glyphs)]):
            st = getattr(EBLC, f"eblc_index_sub_table_{index_fmt}")(None, font)
            st.indexFormat, st.imageFormat = index_fmt, image_fmt
            st.names = [glyphs[g][0] for g in gs]
            st.firstGlyphIndex, st.lastGlyphIndex = gs[0], gs[-1]
            for g in gs:
                name, rows, m = glyphs[g]
                bitmap = cls(None, font)
                if image_fmt in (1, 2):
                    bitmap.metrics = small_metrics(m)
                elif image_fmt in (6, 7):
                    bitmap.metrics = copy.copy(m)
                bitmap.setRows(rows, bitDepth=depth, metrics=m)
                data[name] = bitmap
            if index_fmt in (2, 5):
                st.metrics = copy.copy(glyphs[gs[0]][2])
                st.imageSize = len(data[glyphs[gs[0]][0]].imageData)
            tables.append(st)
        # compound glyphs of two components each: in bounds, out of bounds,
        # and a component without a bitmap
        compounds = [cmap[ord(c)] for c in CHARS[40:46]]
        parts = [(simple[0], simple[1], (0, 0)), (simple[2], simple[3], (1, 1)),
                 (simple[4], simple[5], (40, 0)), (simple[6], cmap[ord("z")], (0, 0)),
                 (simple[7], simple[8], (-1, 0)), (simple[9], simple[9], (0, 2))]
        for fmt, names in ((8, compounds[:3]), (9, compounds[3:])):
            st = EBLC.eblc_index_sub_table_4(None, font)
            st.indexFormat, st.imageFormat = 4, fmt
            st.names = sorted(names, key=font.getGlyphID)
            st.firstGlyphIndex = font.getGlyphID(st.names[0])
            st.lastGlyphIndex = font.getGlyphID(st.names[-1])
            for name in st.names:
                a, b, (dx, dy) = parts[compounds.index(name)]
                bitmap = getattr(EBDT, f"ebdt_bitmap_format_{fmt}")(None, font)
                m = big_metrics(rng, ppem)
                m.width, m.height = ppem, ppem + 1
                bitmap.metrics = small_metrics(m) if fmt == 8 else m
                bitmap.componentArray = []
                for comp, (x, y) in ((a, (0, 0)), (b, (dx, dy))):
                    c = EBDT.EbdtComponent()
                    c.name, c.xOffset, c.yOffset = comp, x, y
                    bitmap.componentArray.append(c)
                data[name] = bitmap
            tables.append(st)
        # a glyph with too little image data
        st = EBLC.eblc_index_sub_table_1(None, font)
        st.indexFormat, st.imageFormat = 1, 7
        broken = cmap[ord(CHARS[46])]
        st.names, st.firstGlyphIndex = [broken], font.getGlyphID(broken)
        st.lastGlyphIndex = st.firstGlyphIndex
        bitmap = EBDT.ebdt_bitmap_format_7(None, font)
        bitmap.metrics = big_metrics(rng, ppem)
        bitmap.metrics.width, bitmap.metrics.height = 9, 9
        bitmap.imageData = b"\xff" * 3
        data[broken] = bitmap
        tables.append(st)
        tables.sort(key=lambda t: t.firstGlyphIndex)
        strike.indexSubTables = tables
        bst.startGlyphIndex = min(t.firstGlyphIndex for t in tables)
        bst.endGlyphIndex = max(t.lastGlyphIndex for t in tables)
        eblc.strikes.append(strike)
        ebdt.strikeData.append(data)
    font["EBLC"], font["EBDT"] = eblc, ebdt
    font.save(path)
    return order


def glyph_tuple(g):
    return (g.width, g.height, g.horiBearingX, g.horiBearingY, g.horiAdvance,
            g.linearHoriAdvance, tuple(g.bbox))


def main():
    nfail = nchecks = nbitmaps = 0

    def check(ok, msg):
        nonlocal nfail, nchecks
        nchecks += 1
        if not ok:
            nfail += 1
            if nfail < 30:
                print(msg)

    # (matplotlib's FT2Font keeps its file open: on Windows the fonts are
    # released before the directory is removed)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for k, (index_fmt, image_fmt) in enumerate(FORMATS):
            path = os.path.join(tmp, f"strikes-{index_fmt}-{image_fmt}.ttf")
            build(path, index_fmt, image_fmt, k)
            name = f"index format {index_fmt}, image format {image_fmt}"
            m, r = mft.FT2Font(path), rft.FT2Font(path)
            check((m.num_fixed_sizes, m.face_flags.value) == (r.num_fixed_sizes, r.face_flags.value),
                  f"{name}: num_fixed_sizes/flags mpl={m.num_fixed_sizes} {m.face_flags!r} "
                  f"rs={r.num_fixed_sizes} {r.face_flags!r}")
            gids = [m.get_char_index(ord(c)) for c in CHARS]
            for px in (11, 12, 13, 16, 17):
                for size, dpi in ((px * 0.72, 100), (px, 72), (px - 0.4, 72)):
                    m.set_size(size, dpi)
                    r.set_size(size, dpi)
                    for gid in gids:
                        for flags in (mft.LoadFlags.NO_SCALE, mft.LoadFlags.NO_HINTING):
                            gm = m.load_glyph(gid, flags)
                            gr = r.load_glyph(gid, rft.LoadFlags(flags.value))
                            check(glyph_tuple(gm) == glyph_tuple(gr),
                                  f"{name}: {size}pt {dpi}dpi glyph {gid} {flags!r} "
                                  f"mpl={glyph_tuple(gm)} rs={glyph_tuple(gr)}")
                            vm, cm = m.get_path()
                            vr, cr = r.get_path()
                            nbitmaps += len(vm) == 0 and gm.width > 0
                            check(np.array_equal(vm, vr) and np.array_equal(cm, cr),
                                  f"{name}: {size}pt {dpi}dpi path {gid} {flags!r}")
                    for s in (CHARS[:20], CHARS[20:47], "AVA Tj", "x"):
                        m.set_text(s, 0, mft.LoadFlags.NO_HINTING)
                        r.set_text(s, 0, rft.LoadFlags.NO_HINTING)
                        a = (m.get_width_height(), m.get_descent())
                        b = (r.get_width_height(), r.get_descent())
                        check(a == b, f"{name}: {size}pt {dpi}dpi set_text {s!r} mpl={a} rs={b}")
                        lm = [(i.glyph_index, i.x, i.y) for i in m._layout(s, mft.LoadFlags.NO_HINTING)]
                        lr = [(i.glyph_index, i.x, i.y) for i in r._layout(s, rft.LoadFlags.NO_HINTING)]
                        check(lm == lr, f"{name}: {size}pt {dpi}dpi _layout {s!r}")
            del m, r
    if not nbitmaps:
        nfail += 1
        print("FreeType loaded no bitmap glyph: the fonts do not test strikes")
    print(f"font strikes diff: {nfail} failures in {nchecks} checks over {len(FORMATS)} fonts "
          f"({nbitmaps} bitmap glyphs)")
    return nfail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
