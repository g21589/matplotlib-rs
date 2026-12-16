import numpy as np
import matplotlib.pyplot as plt

# Titles move above the top x-axis of twins, insets and secondary axes, and
# above offset texts that overlap them; fig.align_titles() aligns them.
fig, axs = plt.subplots(2, 3, figsize=(10, 6))
ax = axs[0, 0]
ax.twiny().set_xlabel("twin top label")
ax.set_title("Title"); ax.set_title("L", loc="left"); ax.set_title("R", loc="right")
ax = axs[0, 1]
ax.plot([0, 1], [0, 1e6])
ax.twinx().plot([0, 1], [0, 2e7])
ax.set_title("Right title", loc="right"); ax.set_title("Left", loc="left")
ax = axs[0, 2]
ax.inset_axes([0.6, 0.7, 0.35, 0.5]).plot([0, 1], [0, 3e6])
ax.set_title("Inset above", loc="right")
ax = axs[1, 0]
sec = ax.secondary_xaxis("top", functions=(lambda x: x * 100, lambda x: x / 100))
sec.set_xlabel("percent")
ax.set_title("Secondary")
ax = axs[1, 1]
ins = ax.inset_axes([0.5, 0.4, 0.4, 0.4])
ins.twiny()
ins.plot([0, 1], [1, 2])
ins.set_title("inset title")
ax.set_title("Inset with twin")
ax = axs[1, 2]
ax2 = ax.twinx()
ax2.secondary_xaxis("top").set_xlabel("sec")
ax.set_title("Twin's secondary")
fig.savefig("titles_twins.png")
fig.savefig("titles_twins_dpi72.png", dpi=72)
fig.savefig("titles_twins_tight.png", bbox_inches="tight")

# aligned titles: top ticks, secondary axes, subfigures and a polar Axes
fig = plt.figure(figsize=(10, 7))
top, bottom = fig.subfigures(2, 1)
axs = top.subplots(1, 4)
axs[1].xaxis.tick_top()
axs[2].secondary_xaxis("top")
axs[3].plot([0, 1], [0, 1e5])
for i, a in enumerate(axs):
    a.set_title(f"T{i}", loc=("left", "center", "right", "center")[i])
top.align_titles()
left, right = bottom.subfigures(1, 2)
a = left.add_subplot(121, projection="polar")
b = left.add_subplot(122)
b.xaxis.tick_top()
a.set_title("polar"); b.set_title("rect")
left.align_titles()
c = right.subplots()
c.twiny().set_xlabel("top", fontsize=16)
c.set_title("Big", fontsize=22, loc="left")
fig.savefig("titles_align.png")

# colorbar titles clear the extend triangles (the outline spine)
fig, axs = plt.subplots(1, 2, figsize=(9, 4))
im = axs[0].imshow(np.arange(100).reshape(10, 10))
fig.colorbar(im, ax=axs[0], extend="max").ax.set_title("cb")
axs[0].set_title("Title")
im = axs[1].imshow(np.arange(100).reshape(10, 10))
fig.colorbar(im, ax=axs[1], extend="both", orientation="horizontal").ax.set_title("cb title")
fig.savefig("titles_colorbar.png")

# twins of Axes placed with add_axes (positions from each twin's own locator)
fig = plt.figure(figsize=(6.3, 4.1))
ax = fig.add_axes([0.117, 0.093, 0.731, 0.777])
ax.plot([0, 1], [0, 3])
ax.twinx().plot([0, 1], [5, 1], "r")
ax.twiny().set_xlim(10, 20)
ax.set_title("add_axes twins")
fig.savefig("titles_add_axes.png")

# a constrained layout that reserves room for the twin's top label
fig, axs = plt.subplots(1, 2, layout="constrained")
axs[0].twiny().set_xlabel("top")
axs[0].set_title("Title 0")
axs[1].inset_axes([0.5, 0.8, 0.4, 0.4])
axs[1].set_title("Title 1")
fig.savefig("titles_constrained.png")
