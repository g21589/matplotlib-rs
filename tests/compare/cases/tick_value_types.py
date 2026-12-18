import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# The formatters get the tick locations as the locators give them: the ints
# of set_xticks and of categories stay ints ("1", not "1.0"), a float32 array
# stays float32, a Python locator's own list is given as it is.  Grid colours
# with an alpha channel give it to the grid lines (over rcParams'), "none"
# stays transparent whatever alpha a line is given.
plt.rcParams["grid.alpha"] = 0.3


class ListLocator(mticker.Locator):
    def __call__(self):
        return [1, 2.5, 4]


fig, axs = plt.subplots(2, 3, figsize=(10, 6))

ax = axs[0, 0]
ax.plot([0, 4], [0, 1])
ax.set_xticks([0, 2, 4])
ax.xaxis.set_major_formatter(lambda x, pos: str(x))
ax.set_yticks(np.array([0.25, 0.75], dtype=np.float32))
ax.yaxis.set_major_formatter("{x}")

ax = axs[0, 1]
ax.bar(["a", "b", "c"], [1, 2, 3])
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"{x!r}"))
ax.set_yticks([0.5, 1.5, 2.5], minor=True)
ax.yaxis.set_minor_formatter(mticker.FormatStrFormatter("%s"))

ax = axs[0, 2]
ax.plot([0, 5], [0, 1])
ax.xaxis.set_major_locator(ListLocator())
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%s"))
ax.xaxis.set_minor_locator(mticker.FixedLocator([0, 3]))
ax.xaxis.set_minor_formatter(lambda x, pos: str(x))
ax.tick_params(which="minor", labelsize=7, labelcolor="tab:red")

ax = axs[1, 0]
ax.plot([0, 3], [0, 3])
ax.grid(color=(0.8, 0, 0, 1), linewidth=3)
ax.yaxis.grid(color="#0000ff80", linewidth=6)

ax = axs[1, 1]
ax.plot([0, 3], [0, 3])
ax.grid(color=("tab:green", 0.9), linewidth=4)
ax.tick_params(axis="y", grid_c=(1, 0, 0, 0.5), grid_linewidth=8)
ax.tick_params(axis="x", grid_color=(0, 0, 1, 0.2), grid_alpha=0.8)

ax = axs[1, 2]
ax.plot([0, 3], [0, 3])
ax.tick_params(axis="y", color="none", length=12, width=4)
ax.grid(axis="x", color="none", linewidth=6)
fig.canvas.draw()
for t in ax.yaxis.get_major_ticks():
    t.tick1line.set_alpha(0.5)
for t in ax.xaxis.get_major_ticks():
    t.gridline.set_alpha(0.7)

fig.savefig("tick_value_types.png", dpi=100)
