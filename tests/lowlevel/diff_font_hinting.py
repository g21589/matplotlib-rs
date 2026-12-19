"""Differential tests of hinted glyph loading (the TrueType bytecode
interpreter) against matplotlib's FT2Font (FreeType 2.14): outlines, metrics,
bitmaps and layout with the load flags of ``text.hinting``."""
import os
import sys
import tempfile

import numpy as np
import matplotlib
from matplotlib.ft2font import FT2Font, LoadFlags, RenderMode

from matplotlib_rs._mplrs import FT2Font as RsFont

FONTDIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
# fonts FreeType hints natively by default (they have hinting programs)
NATIVE = sorted(f for f in os.listdir(FONTDIR)
                if f.endswith(".ttf") and f.startswith(("DejaVu", "cm")))
# every glyph of these, a sample of the others
FULL = {"DejaVuSans.ttf", "DejaVuSerif-Italic.ttf", "DejaVuSansMono-Bold.ttf",
        "cmr10.ttf", "cmex10.ttf", "cmmi10.ttf", "cmsy10.ttf"}
SIZES = [(6, 100), (10, 100), (13.5, 72), (24, 150), (3, 100)]
STRINGS = ["0", "1.0", "\N{MINUS SIGN}0.5", "Hello World", "AVATAR Tj fi fl ffi",
           "x label", "Temperature (°C)", "sin(x)", "1e6", "ÅÉÎõü ñ", "lp", "WAVE",
           "Quick brown fox jumps; over the lazy dog!", "αβγ ΔΩ", "Кириллица",
           "→ ← ↑", " leading space", "trail ", "\t tab"]


def metrics(g):
    return (g.width, g.height, g.horiBearingX, g.horiBearingY, g.horiAdvance,
            g.linearHoriAdvance, tuple(g.bbox))


def same_load(mf, rf, gid, flags):
    """Whether FT_Load_Glyph(gid, flags) gives the same metrics and outline."""
    try:
        gm = metrics(mf.load_glyph(gid, flags))
    except RuntimeError:
        gm = None
    try:
        gr = rf.load(gid, flags.value)
    except ValueError:
        gr = None
    if gm is None or gr is None:
        return gm is gr
    if gm != gr:
        return False
    vm, cm = mf.get_path()
    vr, cr = rf.get_path()
    return np.array_equal(vm, vr) and np.array_equal(cm, cr)


def same_render(mf, rf, gid, flags, mono):
    try:
        mb = mf._render_glyph(gid, flags, RenderMode.MONO if mono else RenderMode.NORMAL)
    except RuntimeError:
        mb = None
    try:
        rb = rf._render_glyph(gid, mono, flags.value)
    except ValueError:
        rb = None
    if mb is None or rb is None:
        return mb is rb
    buf = mb.buffer * 255 if mono else mb.buffer
    return (mb.left, mb.top) == tuple(rb[:2]) and np.array_equal(buf, rb[2])


def loads(rng):
    """Every glyph (or a sample) of the natively hinted fonts, loaded in
    order after one set_size as FreeType keeps its hinting state."""
    nfail = n = 0
    for fname in NATIVE:
        path = os.path.join(FONTDIR, fname)
        mf, rf = FT2Font(path), RsFont(path)
        step = 1 if fname in FULL else 7
        for size, dpi in SIZES:
            mf.set_size(size, dpi)
            rf.set_size(size, dpi)
            for gid in range(int(rng.integers(0, step)), mf.num_glyphs, step):
                n += 1
                if not same_load(mf, rf, gid, LoadFlags.DEFAULT):
                    print(f"hinted load mismatch {fname} {size}@{dpi} gid {gid}")
                    nfail += 1
    return nfail, n


def renders(rng):
    """Hinted bitmaps (antialiased and monochrome) under random transforms:
    STIX is autohinted unless rotated, then hinted natively too."""
    nfail = n = 0
    for fname in NATIVE[::3] + ["STIXGeneral.ttf", "STIXSizOneSymReg.ttf"]:
        path = os.path.join(FONTDIR, fname)
        mf, rf = FT2Font(path), RsFont(path)
        for size, dpi in SIZES:
            for _ in range(40):
                gid = int(rng.integers(1, mf.num_glyphs))
                angle = float(rng.choice([0, 90, 30, 45, -60, 180, 12]))
                if fname.startswith("STIX") and angle % 90 == 0:
                    continue
                cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
                matrix = (0x10000 * np.array([[cos, -sin], [sin, cos]])).round().astype(int)
                delta = [int(rng.integers(-500, 5000)), int(rng.integers(-500, 5000))]
                for mono in (False, True):
                    mf.set_size(size, dpi)
                    rf.set_size(size, dpi)
                    mf._set_transform(matrix, delta)
                    rf._set_transform(matrix.tolist(), delta)
                    n += 1
                    if not same_render(mf, rf, gid, LoadFlags.DEFAULT, mono):
                        print(f"hinted render mismatch {fname} {size}@{dpi} gid {gid} "
                              f"angle {angle} delta {delta} mono {mono}")
                        nfail += 1
    return nfail, n


def other_flags():
    """Native hinting without the autohinter (STIX has no hinting programs)
    and with other targets; the autohinter, which is not ported, loads
    glyphs unhinted."""
    nfail = n = 0
    cases = [("STIXGeneral.ttf", LoadFlags.NO_AUTOHINT),
             ("STIXNonUniIta.ttf", LoadFlags.NO_AUTOHINT | LoadFlags.TARGET_MONO),
             ("DejaVuSans.ttf", LoadFlags.NO_AUTOHINT | LoadFlags.TARGET_MONO),
             # (pp3 is not centred: dotaccent's x hints refer to it)
             ("DejaVuSerif-Bold.ttf", LoadFlags.NO_AUTOHINT | LoadFlags.TARGET_MONO),
             ("DejaVuSerif.ttf", LoadFlags.NO_AUTOHINT | LoadFlags.TARGET_LCD),
             ("cmmi10.ttf", LoadFlags.NO_AUTOHINT | LoadFlags.TARGET_LCD_V),
             ("DejaVuSans-Bold.ttf", LoadFlags.NO_AUTOHINT | LoadFlags.TARGET_LIGHT)]
    for fname, flags in cases:
        path = os.path.join(FONTDIR, fname)
        mf, rf = FT2Font(path), RsFont(path)
        for size, dpi in SIZES[:3]:
            mf.set_size(size, dpi)
            rf.set_size(size, dpi)
            for gid in range(0, mf.num_glyphs, 3):
                n += 1
                if not same_load(mf, rf, gid, flags):
                    print(f"load mismatch {fname} {flags} {size}@{dpi} gid {gid}")
                    nfail += 1
    rf = RsFont(os.path.join(FONTDIR, "STIXGeneral.ttf"))
    rf.set_size(10, 100)
    for flags in (LoadFlags.DEFAULT, LoadFlags.FORCE_AUTOHINT, LoadFlags.TARGET_LIGHT):
        for gid in range(1, 300):
            n += 1
            if rf.load(gid, flags.value) != rf.load(gid, LoadFlags.NO_HINTING.value):
                print(f"autohinted STIX glyph {gid} with {flags} is not loaded unhinted")
                nfail += 1
    return nfail, n


def layouts():
    """Advances, text extents and positions with hinted advances."""
    nfail = n = 0
    for fname in ["DejaVuSans.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSansMono.ttf", "cmr10.ttf"]:
        path = os.path.join(FONTDIR, fname)
        mf, rf = FT2Font(path), RsFont(path)
        for size, dpi in SIZES:
            for flags in (LoadFlags.DEFAULT, LoadFlags.NO_AUTOHINT):
                for s in STRINGS:
                    mf.set_size(size, dpi)
                    rf.set_size(size, dpi)
                    with np.testing.suppress_warnings() as sup:
                        sup.filter(UserWarning)
                        mf.set_text(s, 0.0, flags=flags)
                    w, h = mf.get_width_height()
                    mwhd = (w / 64, h / 64, mf.get_descent() / 64)
                    rwhd = rf.get_width_height_descent(s, flags.value)
                    mitems = [(it.glyph_index, it.x, it.y) for it in mf._layout(s, flags)]
                    ritems = rf._layout(s, flags.value)
                    n += 1
                    if mwhd != rwhd or mitems != ritems:
                        print(f"hinted layout mismatch {fname} {size}@{dpi} {flags} {s!r}: "
                              f"mpl={mwhd} {mitems[:4]} rs={rwhd} {ritems[:4]}")
                        nfail += 1
    return nfail, n


# GETINFO selectors: version, rotated, stretched, variations, grayscale and
# the ClearType bits, which depend on the render mode; all of them
SELECTORS = [1, 2, 4, 8, 32, 64, 256, 1024, 2048, 4096, 0x1FFF]


def build_probe_font(path, prep=None):
    """A font whose glyph programs write what GETINFO returns into a point's
    y, move a point along x after turning the backward compatibility mode
    off and on with INSTCTRL, and hint relative to pp3 (not centred for
    monochrome and LCD rendering). The bundled fonts do none of these."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import newTable
    from fontTools.ttLib.tables import ttProgram

    programs = [f"SVTCA[0] PUSHB[ ] 0 PUSHW[ ] {s} GETINFO[ ] PUSHW[ ] {64 if s == 1 else 4096} "
                "DIV[ ] SCFS[ ]" for s in SELECTORS]
    programs += ["PUSHB[ ] 4 3 INSTCTRL[ ] SVTCA[1] PUSHB[ ] 1 32 SHPIX[ ]",
                 "PUSHB[ ] 0 3 INSTCTRL[ ] SVTCA[1] PUSHB[ ] 1 32 SHPIX[ ]",
                 "SVTCA[1] PUSHB[ ] 0 6 SRP0[ ] MDRP[10100]"]
    names = [".notdef"] + [f"p{i}" for i in range(len(programs))]
    fb = FontBuilder(1024, isTTF=True)
    fb.setupGlyphOrder(names)
    fb.setupCharacterMap({0x41 + i: n for i, n in enumerate(names[1:])})
    glyphs = {}
    for n in names:
        pen = TTGlyphPen(None)
        pen.moveTo((100, 0))
        pen.lineTo((100, 700))
        pen.lineTo((517, 700))
        pen.lineTo((517, 0))
        pen.closePath()
        glyphs[n] = pen.glyph()
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({n: (611, 100) for n in names})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "HintProbe", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    fb.setupPost()
    glyf = fb.font["glyf"]
    for n, asm in zip(names[1:], programs):
        glyf[n].program = ttProgram.Program()
        glyf[n].program.fromAssembly(asm)
    if prep:
        fb.font["prep"] = newTable("prep")
        fb.font["prep"].program = ttProgram.Program()
        fb.font["prep"].program.fromAssembly(prep)
    m = fb.font["maxp"]
    m.maxZones, m.maxTwilightPoints, m.maxStorage = 1, 0, 0
    m.maxFunctionDefs, m.maxInstructionDefs, m.maxStackElements = 0, 0, 16
    m.maxSizeOfInstructions = max(len(glyf[n].program.getBytecode()) for n in names[1:])
    fb.save(path)


def probe(path):
    """Loads of the probe font *path* under every render mode."""
    nfail = n = 0
    name = os.path.basename(path)
    targets = [LoadFlags.TARGET_NORMAL, LoadFlags.TARGET_LIGHT, LoadFlags.TARGET_MONO,
               LoadFlags.TARGET_LCD, LoadFlags.TARGET_LCD_V]
    mf, rf = FT2Font(path), RsFont(path)
    for size, dpi in SIZES:
        mf.set_size(size, dpi)
        rf.set_size(size, dpi)
        for target in targets:
            flags = LoadFlags.NO_AUTOHINT | target
            for gid in range(1, mf.num_glyphs):
                n += 1
                if not same_load(mf, rf, gid, flags):
                    print(f"probe mismatch {name} {size}@{dpi} {flags} gid {gid}")
                    nfail += 1
    return nfail, n


def probes():
    """The probe fonts under every render mode: one with the backward
    compatibility mode, and one whose prep turns it off for every glyph, as
    fonts hinted for ClearType do."""
    nfail = n = 0
    with tempfile.TemporaryDirectory() as d:
        for name, prep in [("probe.ttf", None), ("probe_cleartype.ttf", "PUSHB[ ] 4 3 INSTCTRL[ ]")]:
            path = os.path.join(d, name)
            build_probe_font(path, prep)
            # (the fonts are released before the directory is removed: an
            # open file cannot be deleted on Windows)
            f, m = probe(path)
            nfail += f
            n += m
    return nfail, n


def main():
    rng = np.random.default_rng(0)
    nfail = 0
    for name, test in [("loads", lambda: loads(rng)), ("renders", lambda: renders(rng)),
                       ("other flags", other_flags), ("probes", probes), ("layouts", layouts)]:
        f, n = test()
        print(f"hinting {name}: {f} failures of {n}")
        nfail += f
    print(f"hinting diff: {nfail} failures")
    return nfail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
