import matplotlib.artist as martist
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text


class Item(martist.Artist):
    """An artist drawing a box and a figure text (as the gallery's menu)."""

    def __init__(self, fig, x, y, label):
        super().__init__()
        self.set_figure(fig)
        self.label = fig.text(x + 0.1, y + 0.1, label, transform=fig.dpi_scale_trans,
                              size=15)
        self.rect = Rectangle((x, y), 1.5, 0.4, transform=fig.dpi_scale_trans,
                              facecolor="yellow", alpha=0.3)

    def draw(self, renderer):
        self.rect.draw(renderer)
        self.label.draw(renderer)


# artists put in the figure's lists directly, not by add_artist & co.
fig = plt.figure(figsize=(6, 4))
fig.subplots_adjust(left=0.45)
ax = fig.add_subplot()
ax.plot([0, 1], [1, 0])
for i, label in enumerate(["open", "close", "save as"]):
    fig.artists.append(Item(fig, 0.5, 3 - 0.5 * i, label))
fig.lines.append(Line2D([0.05, 0.4], [0.1, 0.3], transform=fig.transFigure,
                        figure=fig, color="red", linewidth=3))
fig.patches.append(Rectangle((0.05, 0.35), 0.3, 0.1, transform=fig.transFigure,
                             figure=fig, facecolor="green", zorder=-1))
fig.texts.append(Text(0.2, 0.05, "appended text", transform=fig.transFigure,
                      figure=fig, color="blue"))
gone = fig.text(0.05, 0.95, "taken out of the list")
fig.texts.remove(gone)
fig.savefig("figure_lists.png")

# changed after a draw: cleared, reordered, put back
fig.artists.clear()
first = fig.text(0.1, 0.6, "first", fontsize=30, color="orange")
second = fig.text(0.12, 0.61, "second", fontsize=30, color="purple")
fig.texts.reverse()
fig.texts.append(gone)
fig.savefig("figure_lists_changed.png")

# subfigures
fig = plt.figure(figsize=(6, 3))
left, right = fig.subfigures(1, 2)
left.set_facecolor("0.9")
left.artists.append(Item(left, 0.3, 1.0, "in subfigure"))
right.lines.append(Line2D([0.1, 0.9], [0.1, 0.9], transform=right.transSubfigure,
                          figure=right, linewidth=5))
right.texts.append(Text(0.5, 0.5, "right", transform=right.transSubfigure,
                        figure=right, fontsize=20))
fig.savefig("figure_lists_subfigures.png")
