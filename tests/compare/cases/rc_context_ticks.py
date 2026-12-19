import matplotlib.pyplot as plt

# Ticks made in an rc_context keep its sizes, colours and label sizes after
# it; the grid lines too, with properties of the lines (dash_capstyle) the
# Rust lines do not hold themselves.
with plt.rc_context({"xtick.color": "r", "xtick.major.size": 10, "grid.color": "g",
                     "axes.grid": True, "ytick.labelsize": 14,
                     "lines.dash_capstyle": "round"}):
    fig, axs = plt.subplots(1, 2)
axs[0].plot([0, 1], [0, 1])
axs[1].grid(True, linestyle="--", linewidth=3)
fig.savefig("rc_context_ticks.png")

# the tick sizes count in layouts (the extent of the spines)
with plt.rc_context({"ytick.right": True, "ytick.major.size": 4}):
    fig, ax = plt.subplots(layout="constrained")
ax.plot([0, 1], [0, 1])
fig.savefig("rc_context_ticks_constrained.png")
print("pos", ax.get_position().bounds)
for t in ax.yaxis.get_major_ticks()[:3]:
    print(t._size, t.tick1line.get_markersize(), t.tick2line.get_markersize(), t.get_pad(),
          t.label1.get_transform().transform((0, 0)), t.tick2line.get_visible())
