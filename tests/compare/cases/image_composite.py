import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import FigureImage
from matplotlib.patches import Circle

# In vector output (and with Agg when `fig.suppressComposite` is False),
# images that follow each other among the artists of an Axes or a figure,
# sorted by zorder, are composited into one image where they can be
# (`_draw_list_compositing_images`): not those with interpolation "none",
# a clip path or clip_on=False, nor across other artists, nor those
# rasterized below the rasterization zorder; invisible images next to
# others are composited too.
img = np.add.outer(np.linspace(0, 1, 30), np.linspace(0, 1, 40))


def images(fig):
    axs = fig.subplots(2, 3)
    ax = axs[0, 0]  # three images composited; one alone after a line and
    # one alone after a text
    ax.imshow(img, cmap="viridis", extent=(0, 40, 0, 30))
    ax.imshow(img[::-1], cmap="magma", extent=(5, 25, 5, 20), alpha=0.7)
    ax.imshow(img.T, cmap="gray", extent=(20, 38, 12, 28), alpha=0.6)
    ax.plot([0, 40], [0, 30], lw=3, zorder=0.5)
    ax.imshow(img, cmap="cool", extent=(2, 12, 18, 28), zorder=1)
    ax.text(14, 3, "text", zorder=1.5, size=14)
    ax.imshow(img, cmap="spring", extent=(28, 38, 2, 10), zorder=2)

    ax = axs[0, 1]  # interpolation "none" between two others
    ax.imshow(img, cmap="viridis", extent=(0, 40, 0, 30))
    ax.imshow(img[::-1], cmap="magma", extent=(5, 25, 5, 20), interpolation="none")
    ax.imshow(img.T, cmap="gray", extent=(20, 38, 12, 28), alpha=0.6)
    ax.imshow(img, cmap="cool", extent=(2, 12, 18, 28))

    ax = axs[0, 2]  # an invisible image next to a visible one
    ax.imshow(img, cmap="viridis", extent=(0, 40, 0, 30))
    ax.imshow(img[::-1], cmap="magma", extent=(5, 25, 5, 20)).set_visible(False)
    ax.set_xlim(-5, 45)

    ax = axs[1, 0]  # two invisible images, and one alone
    ax.imshow(img, cmap="viridis", extent=(0, 40, 0, 30)).set_visible(False)
    ax.imshow(img[::-1], cmap="magma", extent=(5, 25, 5, 20)).set_visible(False)
    ax.plot([0, 40], [30, 0], lw=2)
    ax.imshow(img, cmap="gray", extent=(10, 20, 10, 20), zorder=3).set_visible(False)
    ax.set_xlim(-5, 45)
    ax.set_ylim(-5, 35)

    ax = axs[1, 1]  # a clip path, clip_on=False
    ax.imshow(img, cmap="viridis", extent=(0, 40, 0, 30))
    im = ax.imshow(img[::-1], cmap="magma", extent=(5, 25, 5, 20))
    im.set_clip_path(Circle((15, 12), 6, transform=ax.transData))
    ax.imshow(img.T, cmap="gray", extent=(20, 38, 12, 28), alpha=0.6)
    ax.imshow(img, cmap="cool", extent=(30, 50, 20, 34), clip_on=False)
    ax.imshow(img, cmap="spring", extent=(-6, 6, -4, 6), alpha=0.5)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 30)

    ax = axs[1, 2]  # images rasterized below the rasterization zorder
    ax.set_rasterization_zorder(0.5)
    ax.imshow(img, cmap="viridis", extent=(0, 40, 0, 30))
    ax.imshow(img[::-1], cmap="magma", extent=(5, 25, 5, 20), alpha=0.7)
    ax.imshow(img.T, cmap="gray", extent=(20, 38, 12, 28), alpha=0.6, zorder=1)
    ax.imshow(img, cmap="cool", extent=(2, 12, 18, 28), zorder=1)

    # images of the figure, and of a subfigure
    fig.figimage(np.tile(img, (2, 2)), 10, 10, cmap="viridis", alpha=0.8)
    fig.figimage(img, 60, 30, cmap="magma", alpha=0.8)
    return axs


fig = plt.figure(figsize=(9, 6))
images(fig)
fig.savefig("image_composite.png")

fig = plt.figure(figsize=(9, 6))
fig.suppressComposite = True  # (each image drawn by itself)
images(fig)
fig.savefig("image_composite_suppressed.png")

fig = plt.figure(figsize=(9, 6))
fig.suppressComposite = False  # (composited with Agg too)
images(fig)
fig.savefig("image_composite_agg.png")

fig = plt.figure(figsize=(9, 6))
images(fig)
with plt.rc_context({"image.composite_image": False}):
    fig.savefig("image_composite_rc.png")



def figure_image(sf, data, x, y, **kwargs):
    im = FigureImage(sf, offsetx=x, offsety=y, **kwargs)
    im.set_data(data)
    sf.add_artist(im)


fig = plt.figure(figsize=(9, 6))
top, bottom = fig.subfigures(2, 1)
top.subplots(1, 2)[0].imshow(img, cmap="viridis")
figure_image(top, img, 20, 320, cmap="magma")
figure_image(top, img[::-1], 40, 330, cmap="gray", alpha=0.7)
ax = bottom.subplots()
ax.imshow(img, cmap="viridis")
ax.imshow(img[::-1], cmap="magma", alpha=0.5, extent=(10, 30, 25, 5))
figure_image(bottom, img, 200, 10, cmap="cool")
figure_image(bottom, img, 230, 20, cmap="spring", alpha=0.6)
fig.savefig("image_composite_subfigures.png")

# artists rasterized below the rasterization zorder are drawn as one image,
# or as one image each if the figure's `suppressComposite`
for suppress in (None, True):
    fig, ax = plt.subplots(figsize=(4, 3))
    fig.suppressComposite = suppress
    ax.set_rasterization_zorder(2.2)
    ax.plot([0, 1], [0, 1], lw=4)
    ax.plot([0, 1], [1, 0], lw=4)
    ax.add_patch(Circle((0.5, 0.5), 0.2, alpha=0.5))
    ax.imshow(img, extent=(0.1, 0.4, 0.6, 0.9), zorder=1.5, aspect="auto")
    ax.imshow(img, extent=(0.2, 0.5, 0.5, 0.8), zorder=1.5, aspect="auto", alpha=0.5)
    ax.text(0.6, 0.1, "rasterized", zorder=2.1)
    ax.plot([0, 1], [0.5, 0.5], lw=3, zorder=2.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig("image_composite_raster%s.png" % ("_suppressed" if suppress else ""))
