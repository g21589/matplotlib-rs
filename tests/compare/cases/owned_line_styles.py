import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# Line styles set on the tick and grid lines the Rust core owns, with draws
# in between (their views then read the Rust lines again): the dashes keep
# the style's, also as the widths change after it.
fig, axs = plt.subplots(2, 3, figsize=(9, 6))
for ax in axs.flat:
    ax.plot([0, 1], [0, 1])
    ax.grid(True)
fig.canvas.draw()

ax = axs[0, 0]
gls = ax.xaxis.get_gridlines()
for gl, style in zip(gls[1:], [":", "-.", "--", (0, (5, 2, 1, 2)), (3, [4, 2])]):
    gl.set_linestyle(style)
fig.canvas.draw()
for gl in ax.xaxis.get_gridlines()[1:]:
    gl.set_linewidth(2.5)
for t in ax.yaxis.get_major_ticks()[1:4]:
    t.gridline.set_linestyle(":")
    t.tick1line.set_linestyle("-.")
    t.tick1line.set_marker("")  # (the line, not the tick mark)

ax = axs[0, 1]
# (the dashes of the rcParams of when the style was set)
with plt.rc_context({"lines.dotted_pattern": [1, 3], "lines.dashdot_pattern": [5, 1, 2, 1]}):
    ax.xaxis.get_major_ticks()[2].gridline.set_linestyle(":")
    ax.yaxis.get_major_ticks()[2].gridline.set_linestyle("-.")
fig.canvas.draw()
ax.xaxis.get_major_ticks()[2].gridline.set_linewidth(2)
ax.yaxis.get_major_ticks()[2].gridline.set_linewidth(1.5)
ax.set_title("rcParams of then")

ax = axs[0, 2]
ax.xaxis.get_major_ticks()[2].gridline.set_linestyle(":")
ax.xaxis.get_major_ticks()[3].gridline.set_linestyle((0, (6, 2)))
fig.canvas.draw()
ax.tick_params(axis="x", grid_linewidth=2.5)
ax.tick_params(axis="y", grid_linestyle=(0, (4, 1, 1, 1)), grid_linewidth=1.5)
fig.canvas.draw()
ax.yaxis.get_major_ticks()[1].gridline.set_linewidth(3)
ax.set_title("tick parameters")

ax = axs[1, 0]
# (new ticks copy the first tick's lines)
first = ax.xaxis.get_major_ticks()[0]
first.gridline.set_linestyle(":")
first.gridline.set_linewidth(1.5)
fig.canvas.draw()
ax.xaxis.set_major_locator(MultipleLocator(0.1))
fig.canvas.draw()
for t in ax.xaxis.get_major_ticks()[8:]:
    t.gridline.set_linewidth(2)
ax.set_title("new ticks")

ax = axs[1, 1]
gls = ax.get_xgridlines()
for gl in gls:
    gl.set_linestyle(":")
fig.canvas.draw()
for gl in gls:
    gl.set_linewidth(2)
fig.canvas.draw()
gls[2].set_linestyle("-")
gls[3].set_linestyle((0, (1, 1.65)))
fig.canvas.draw()
gls[3].set_linewidth(1)
gls[4].set_linestyle("dotted")
ax.set_title("held lines")

ax = axs[1, 2]
ax.xaxis.get_major_ticks()[1].gridline.set_dashes([2, 1])
src = ax.yaxis.get_major_ticks()[1].gridline
src.set_linestyle("-.")
ax.yaxis.get_major_ticks()[3].gridline.update_from(src)
ax.yaxis.get_major_ticks()[2].gridline.set(linestyle=":", linewidth=2)
fig.canvas.draw()
ax.xaxis.get_major_ticks()[1].gridline.set_linewidth(2)
ax.yaxis.get_major_ticks()[3].gridline.set_linewidth(2.5)
ax.set_title("set_dashes, update_from, set")
fig.savefig("owned_line_styles.png")
