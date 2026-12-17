import matplotlib.pyplot as plt
import numpy as np

# align_xlabels / align_ylabels with constrained layout (the gallery's
# "Align labels and titles"): labels of a row or column placed from the tick
# labels of all its axes, at draw and in the layout
fig, axs = plt.subplots(2, 3, figsize=(8.9, 5.5),
                        layout='constrained', gridspec_kw={'wspace': 0.1})
for ax in axs.flat:
    scale = 2000 if ax.get_subplotspec().is_first_row() else 1
    ax.plot(scale * (1 - np.exp(-np.linspace(0, 5, 100))))
    if ax.get_subplotspec().is_last_row():
        ax.set_xlabel('xlabel', bbox=dict(facecolor='yellow', pad=5, alpha=0.2))
    ax.set_ylabel('ylabel', bbox=dict(facecolor='yellow', pad=5, alpha=0.2))
    ax.set_ylim(0, scale)
axs[0, 0].xaxis.tick_top()
axs[1, 2].tick_params(axis='x', rotation=55)
axs[0, 0].set_title('ylabels not aligned')
fig.align_titles()
fig.align_xlabels()
fig.align_ylabels(axs[:, 1])
axs[0, 1].set_title('fig.align_ylabels()')
for ax in axs[:, 2]:
    ax.yaxis.set_label_coords(-0.3, 0.5)
axs[0, 2].set_title('ylabels manually aligned')
fig.savefig("align_labels_constrained.png")

# no layout engine; x labels on top (which place the aligned titles), y
# labels on the right, tick labels of different extents
fig, axs = plt.subplots(2, 2, figsize=(7, 5))
fig.subplots_adjust(left=0.15, right=0.8, top=0.8, wspace=0.5, hspace=0.6)
for i, ax in enumerate(axs.flat):
    ax.plot(np.arange(10) * 10 ** (2 * i), np.arange(10) * 10 ** (3 * i))
    ax.set_xlabel(f"x label {i}")
    ax.set_ylabel(f"y label {i}")
    ax.set_title(f"title {i}")
for ax in axs[0]:
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
axs[0, 1].tick_params(axis="x", labelrotation=70)
for ax in axs[:, 1]:
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
axs[1, 1].tick_params(axis="y", labelsize=16)
fig.align_labels()
fig.align_titles()
fig.savefig("align_labels_top_right.png")
for ax in axs.flat:
    print([round(v, 6) for v in ax.xaxis.label.get_position()],
          [round(v, 6) for v in ax.yaxis.label.get_position()],
          [round(v, 6) for v in ax.title.get_position()])

# subfigures (the groups are the figure's), and saving with a tight bbox
fig = plt.figure(figsize=(7, 4), layout="constrained")
left, right = fig.subfigures(1, 2)
axl = left.subplots(2, 1)
axl[0].plot([0, 1e5], [0, 1e5])
axl[1].plot([0, 1], [0, 1])
for ax in axl:
    ax.set_ylabel("aligned")
left.align_ylabels()
axr = right.subplots(1, 2)
axr[0].plot([0, 1], [0, 1])
axr[1].plot([0, 1], [0, 1])
axr[1].tick_params(axis="x", labelrotation=90, labelsize=14)
for ax in axr:
    ax.set_xlabel("aligned")
right.align_xlabels()
fig.savefig("align_labels_subfigures.png", bbox_inches="tight")
