import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

# Path effects on the artists of the axes the Rust core owns: grid, tick and
# axis lines, tick and axis labels, titles.
stroke = [pe.withStroke(linewidth=4, foreground="r")]
fig, axs = plt.subplots(2, 3, figsize=(9, 6))
ax = axs[0, 0]
ax.imshow(np.arange(25).reshape(5, 5))
ax.grid(True, linestyle="-", path_effects=[pe.withStroke(linewidth=3, foreground="w")])
ax = axs[0, 1]
ax.plot([0, 1], [0, 1])
ax.set_title("Title", path_effects=stroke)
ax.set_xlabel("xlabel", path_effects=stroke)
ax = axs[0, 2]
ax.plot([0, 1], [0, 1])
for t in ax.get_xticklabels():
    t.set_path_effects(stroke)
ax.xaxis.get_major_ticks()[1].tick1line.set_path_effects(stroke)
ax = axs[1, 0]
ax.plot([0, 10], [0, 1])
ax.grid(True, which="both", path_effects=[pe.SimpleLineShadow(), pe.Normal()])
ax.minorticks_on()
ax = axs[1, 1]
ax.plot([0, 1], [0, 1])
ax.tick_params(grid_path_effects=[pe.withStroke(linewidth=5, foreground="y")], grid_alpha=0.5)
ax.grid(True)
ax.set_xlim(0, 3)  # (more ticks, made after the parameters)
ax = axs[1, 2]
ax.plot([0, 1], [0, 1])
# (grid line properties the Rust lines do not hold themselves)
ax.grid(True, dash_capstyle="round", linestyle="--", linewidth=4, solid_capstyle="round")
fig.savefig("owned_path_effects.png")

# rcParams["path.effects"]: every artist made in the context has them, the
# spines, ticks and labels of the axes too (as with plt.xkcd)
with plt.rc_context({"path.effects": [pe.withStroke(linewidth=4, foreground="w")],
                     "axes.edgecolor": "C0"}):
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1, 2], [0, 2, 1], lw=3)
    ax.set_title("rc path effects")
    ax.set_xlabel("x")
    ax.grid(True)
    fig.savefig("owned_path_effects_rc.png")
