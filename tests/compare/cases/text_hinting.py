import matplotlib.pyplot as plt

# Hinted text (the comparisons' rc has text.hinting: no_hinting): FreeType's
# TrueType bytecode interpreter changes glyph shapes and advances, and with
# them text extents and layouts. DejaVu and Computer Modern have hinting
# programs, so FreeType hints them natively. It autohints STIX (not ported)
# unless the rc says "native": rotated off the axes, the glyphs of STIX text
# are hinted natively, but text is laid out unrotated, with the autohinter.
FAMILIES = ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono", "cmr10", "cmss10", "cmtt10"]
extents = []


def record(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for i, t in enumerate(fig.findobj(lambda a: hasattr(a, "get_text") and a.get_text())):
        b = t.get_window_extent(r)
        extents.append(f"{name} {i} {t.get_text()!r} {b.x0:.6f} {b.y0:.6f} {b.width:.6f} {b.height:.6f}")
    for i, ax in enumerate(fig.axes):
        extents.append(f"{name} axes {i} " + " ".join(f"{v:.6f}" for v in ax.get_position().bounds))


with plt.rc_context({"text.hinting": "default"}):
    fig = plt.figure(figsize=(7, 5))
    for i, fam in enumerate(FAMILIES):
        for j, size in enumerate([4, 7, 10, 13.5, 20]):
            fig.text(0.01 + 0.165 * i, 0.95 - 0.08 * j, f"Ag {size} fi", family=fam, size=size)
    for j, size in enumerate([6, 9, 14.4]):
        fig.text(0.01 + 0.2 * j, 0.5, f"mono {size} Wg", size=size, antialiased=False)
    for ang in [0, 15, 45, 90, 180, 270, -33]:
        fig.text(0.25, 0.2, f"  rotated {ang}", rotation=ang, size=9, rotation_mode="anchor")
    fig.text(0.05, 0.05, "mono 30° Ag", size=11, rotation=30, antialiased=False)
    fig.text(0.5, 0.33, r"$\frac{a}{b} + \sqrt{x^2+y_1}\ \sum_{i=0}^n \int_0^\infty e^{-t}dt$",
             size=13, math_fontfamily="cm")
    fig.text(0.5, 0.2, r"$\alpha_i^2 + \beta\cdot x_{j}$ text", size=12)
    fig.text(0.5, 0.08, "bold italic", weight="bold", style="italic", size=12,
             bbox=dict(boxstyle="round", fc="0.9"))
    fig.savefig("text_hinting_fonts.png")
    fig.savefig("text_hinting_fonts_dpi72.png", dpi=72)
    record(fig, "fonts")

    # layouts sized by hinted text
    fig, axs = plt.subplots(2, 2, figsize=(6, 4.5))
    for k, ax in enumerate(axs.flat):
        ax.plot([0, 10 ** k], [0, 3], label=f"line {k}")
        ax.set_title(f"Title {k} (°C)")
        ax.set_xlabel(r"time $t_{k}$ [s]")
        ax.set_ylabel("Voltage")
        ax.legend(loc="upper left")
    axs[1, 1].tick_params(labelrotation=30)
    fig.tight_layout()
    fig.savefig("text_hinting_tight.png")
    record(fig, "tight")

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    im = ax.imshow([[0, 1], [2, 3]])
    fig.colorbar(im, ax=ax, label="Colour bar label")
    fig.suptitle("Constrained suptitle")
    ax.set_xlabel("x label")
    fig.savefig("text_hinting_constrained.png", dpi=110)
    record(fig, "constrained")

with plt.rc_context({"text.hinting": "native"}):
    fig = plt.figure(figsize=(5, 3))
    for i, fam in enumerate(["STIXGeneral", "DejaVu Sans", "cmr10"]):
        for j, size in enumerate([6, 10, 16]):
            fig.text(0.02 + 0.33 * i, 0.9 - 0.15 * j, f"Ag {size} fi", family=fam, size=size)
    fig.text(0.05, 0.3, r"$\sum_i \alpha_i \mathcal{C} \sqrt{\frac{x}{y}}$", size=14, math_fontfamily="stix")
    fig.text(0.55, 0.3, r"$\mathcal{N}(\mu, \sigma^2)$", size=14)
    fig.text(0.05, 0.1, "STIX mono", family="STIXGeneral", size=10, antialiased=False)
    fig.text(0.6, 0.05, "STIX 30° Ag", family="STIXGeneral", size=11, rotation=30)
    fig.savefig("text_hinting_native.png")
    record(fig, "native")

# the other names of these settings
for hinting in ["either", "no_autohint"]:
    with plt.rc_context({"text.hinting": hinting}):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([0, 1e5], [0, 3])
        ax.set_title(f"text.hinting: {hinting}")
        ax.set_xlabel("x label")
        fig.savefig(f"text_hinting_{hinting}.png", dpi=90)
        record(fig, hinting)

with open("text_hinting_extents.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(extents) + "\n")
