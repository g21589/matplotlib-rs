import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox, TransformedBbox

# Clip boxes are evaluated when drawing: they follow the transform they are
# given through layouts and the dpi of savefig.  `set_clip_path(rect)`
# clips to a snapshot of the rectangle, so the artists clipped to an Axes
# patch before `ax.patch.set_bounds` keep the box of the Axes (as do the
# grid lines and the ticks made later), and those clipped after it are
# clipped to the new rectangle.
fig, axs = plt.subplots(2, 2, figsize=(7, 6))
ax = axs[0, 0]
ax.grid(True)
ax.plot([0, 1], [0, 1], lw=8)
ax.patch.set_bounds(0.1, 0.2, 0.5, 0.6)
ax.patch.set_facecolor("lightyellow")
ax.plot([0, 1], [1, 0], lw=8)
ax.bar([0.2, 0.5, 0.8], [0.5, 1.2, 0.3], width=0.2)
ax.scatter([0.3, 0.9], [0.9, 0.3], s=500)
ax.fill_between([0, 1], [0.1, 0.3], [0.2, 0.5], alpha=0.5)
ax.axhline(0.7, lw=4, color="k")
ax.text(0.05, 0.62, "clipped text, clip_on=True", clip_on=True, size=11)
ax.set_xticks(np.linspace(0, 1, 9))  # (new ticks, clipped as the first)

ax = axs[0, 1]
img = np.add.outer(np.linspace(0, 1, 60), np.linspace(0, 1, 80))
ax.imshow(img, cmap="viridis")
ax.patch.set_bounds(0.25, 0.25, 0.5, 0.5)
ax.imshow(img[::-1], cmap="magma", extent=(0, 80, 60, 30), alpha=0.8)
ax.add_patch(Rectangle((5, 5), 70, 50, fc="none", ec="r", lw=6))

ax = axs[1, 0]
(ln,) = ax.plot(np.linspace(0, 10, 50), np.sin(np.linspace(0, 10, 50)), lw=6)
ln.set_clip_box(TransformedBbox(Bbox([[0.2, 0.1], [0.7, 0.8]]), ax.transAxes))
(ln2,) = ax.plot([0, 10], [-1, 1], lw=6)
ln2.set_clip_box(TransformedBbox(Bbox([[2, -0.5], [6, 0.5]]), ax.transData))
ax.set_xlim(0, 12)  # (the data clip box follows the view limits)

ax = axs[1, 1]
frame = Rectangle((0.5, 0.2), 4, 0.6, fc="none", ec="g", lw=2)
ax.add_patch(frame)
(ln3,) = ax.plot(np.linspace(0, 6, 40), np.cos(np.linspace(0, 6, 40)) * 0.5 + 0.5, lw=5)
ln3.set_clip_path(frame)  # (the clip box of a data rectangle)
ax.set_xlim(0, 6)
ax.set_ylim(0, 1)

fig.savefig("clip_boxes.png")
fig.savefig("clip_boxes_dpi50.png", dpi=50)
fig.tight_layout()
fig.savefig("clip_boxes_tight.png")
print(axs[0, 0].lines[0].get_clip_box().bounds, axs[0, 0].lines[1].get_clip_box().bounds)
