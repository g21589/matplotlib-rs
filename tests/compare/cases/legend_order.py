import matplotlib.pyplot as plt

fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))

# a legend kept with add_artist when ax.legend makes the next one
ax = axs[0]
line1, = ax.plot([1, 2, 3], label="Line 1", linestyle="--")
line2, = ax.plot([3, 2, 1], label="Line 2", linewidth=4)
first = ax.legend(handles=[line1], loc="upper right")
ax.add_artist(first)
ax.legend(handles=[line2], loc="lower right")

# the legend is drawn after the child axes of the same zorder
ax = axs[1]
ax.plot([0, 1], [0, 1], label="diagonal")
inset = ax.inset_axes([0.45, 0.55, 0.5, 0.4])
inset.plot([0, 1], [1, 0], "r")
inset.set_facecolor("lightyellow")
ax.legend(loc="upper right", fontsize=14)

# a legend outside the axes is in the tight bbox
ax = axs[2]
ax.plot([0, 1], [1, 0], label="outside")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
ax.set_title("legend order")
fig.savefig("legend_order.png", bbox_inches="tight")
