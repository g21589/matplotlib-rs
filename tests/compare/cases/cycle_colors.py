import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Texts and lines resolve colours of the property cycle ("C1") as they are
# drawn: each save below draws them with the cycle of its time.
fig, axs = plt.subplots(2, 3, figsize=(12, 6))
ax = axs[0, 0]
ax.plot([0, 1], [0, 1], "C1", label="C1 line")
ax.plot([0, 1], [1, 0], color="C2", marker="o", markersize=12, markerfacecolor="C3",
        markeredgecolor=("C4", 0.5), markeredgewidth=3, label="C2 line")
ax.plot([0, 1], [0.5, 0.5], color="C0", linestyle="--", gapcolor="C5", linewidth=4)
ax.text(0.3, 0.7, "C0 text", color="C0", fontsize=14)
ax.set_title("title C3", color="C3")
ax.set_xlabel("xlabel C1", color="C1")
ax.tick_params(axis="x", colors="C2")
ax.grid(True, color="C4")
ax.legend(loc="lower right")

# the lines of one call (a batch), a boxplot and a pie with cycle colours
ax = axs[0, 1]
ax.plot(np.arange(10), np.arange(30).reshape(10, 3) % 7, color="C5")
ax.boxplot([np.arange(10), np.arange(5, 20)], medianprops={"color": "C1"},
           whiskerprops={"color": "C2"})
axs[1, 0].pie([1, 2, 3], labels=["a", "b", "c"], textprops={"color": "C3"})
bars = axs[1, 1].bar([1, 2, 3], [3, 1, 2], color="0.8")
axs[1, 1].bar_label(bars, color="C1", fontsize=14)
axs[1, 1].yaxis.label.set_color("C2")
axs[1, 1].set_ylabel("ylabel C2")

# boxplots and lines drawn as batches (boxplot's medians and means are "C1"
# and "C2" by default), as they are and once their artists were changed
ax = axs[0, 2]
ax.boxplot(np.linspace(0, 1, 60).reshape(20, 3) ** 2, showmeans=True)
ax.plot(np.array([0.5, 3.5]), np.linspace(0, 1, 80).reshape(2, 40), color="C3", lw=0.5)
ax = axs[1, 2]
bp = ax.boxplot(np.linspace(0, 1, 40).reshape(20, 2) ** 3, showmeans=True)
bp["medians"][0].set_linewidth(3)
lines = ax.plot(np.array([0.5, 2.5]), np.linspace(0, 1, 80).reshape(2, 40), color="C4",
                lw=0.5)
lines[3].set_linewidth(2)
fig.savefig("cycle_colors_default.png")

cycle = plt.cycler(color=["#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
                          "#1f77b4"])
with plt.rc_context({"axes.prop_cycle": cycle}):
    fig.savefig("cycle_colors_context.png")
fig.savefig("cycle_colors_restored.png")
mpl.rcParams["axes.prop_cycle"] = plt.cycler(
    color=["red", "green", "blue", "orange", "purple", "black"])
fig.savefig("cycle_colors_set.png")
for t in [axs[0, 0].title, axs[0, 0].xaxis.label, axs[1, 1].yaxis.label]:
    print(t.get_color())
print([ln.get_color() for ln in axs[0, 0].lines])
