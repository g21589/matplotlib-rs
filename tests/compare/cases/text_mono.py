import matplotlib.pyplot as plt

# Non-antialiased text: FreeType's monochrome rasterizer (with its drop-out
# control, high precision below 24 ppem and band splitting for large glyphs)
fig = plt.figure(figsize=(7, 5))
for i, fam in enumerate(["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono", "STIXGeneral", "cmr10"]):
    for j, size in enumerate([3, 6, 9, 14.4, 23]):
        fig.text(0.01 + 0.2 * i, 0.95 - 0.12 * j, f"Ag {size} fi", family=fam, size=size, antialiased=False)
for ang in [0, 15, 45, 90, 180, 250, -33]:
    fig.text(0.25, 0.2, f"  rotated {ang}", rotation=ang, size=10, antialiased=False, rotation_mode="anchor")
fig.text(0.5, 0.3, r"$\frac{a}{b} + \sqrt{x^2+y_1}\ \int_0^\infty e^{-t}dt$", size=13, antialiased=False)
fig.text(0.5, 0.15, r"$\sum_i \alpha_i \mathcal{C}$", size=12, antialiased=False, math_fontfamily="stix", rotation=12)
fig.text(0.55, 0.38, "Wg@", size=90, antialiased=False, alpha=0.4, color="tab:blue")
fig.text(0.5, 0.05, "bold italic", weight="bold", style="italic", size=12, antialiased=False,
         bbox=dict(boxstyle="round", fc="0.9"))
fig.savefig("text_mono.png")
fig.savefig("text_mono_dpi200.png", dpi=200)

# text.antialiased in the rc: tick labels, axis labels, title, legend, offset text
with plt.rc_context({"text.antialiased": False}):
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1e5], [0, 3], label="line")
    ax.set_title("Title $x^2$")
    ax.set_xlabel("x label")
    ax.set_ylabel("y label")
    ax.annotate("note", (5e4, 1.5), xytext=(2e4, 2.5), arrowprops=dict(arrowstyle="->"))
    ax.legend()
    fig.savefig("text_mono_rc.png", dpi=72)
