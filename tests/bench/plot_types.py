"""Cases from Matplotlib 3.11.2's plot types index missing from basic_charts.

Data generation and projection choice happen before the timer starts.
Each function returns a callable that makes one plotting call.
"""
import numpy as np


def stairs(rng):
    y = rng.normal(size=50_000)
    return lambda ax: ax.stairs(y)


def eventplot(rng):
    times = rng.uniform(size=(50, 1_000))
    return lambda ax: ax.eventplot(times)


def ecdf(rng):
    x = rng.normal(size=250_000)
    return lambda ax: ax.ecdf(x)


def contour(rng):
    t = np.linspace(-3, 3, 500)
    x, y = np.meshgrid(t, t)
    z = np.sin(3 * x) * np.cos(2 * y) + 0.05 * rng.normal(size=x.shape)
    return lambda ax: ax.contour(x, y, z, levels=20)


def _field(n):
    t = np.linspace(-2, 2, n)
    x, y = np.meshgrid(t, t)
    return x, y, -y * 10, x * 10


def barbs(rng):
    field = _field(50)
    return lambda ax: ax.barbs(*field, length=4)


def quiver(rng):
    field = _field(100)
    return lambda ax: ax.quiver(*field)


def streamplot(rng):
    field = _field(100)
    return lambda ax: ax.streamplot(*field, density=1.5)


def _tri(rng, n=10_000):
    x, y = rng.uniform(-3, 3, size=(2, n))
    return x, y, np.sin(x * 2) * np.cos(y * 2)


def tricontour(rng):
    xyz = _tri(rng)
    return lambda ax: ax.tricontour(*xyz, levels=20)


def tricontourf(rng):
    xyz = _tri(rng)
    return lambda ax: ax.tricontourf(*xyz, levels=20)


def tripcolor(rng):
    xyz = _tri(rng)
    return lambda ax: ax.tripcolor(*xyz)


def triplot(rng):
    x, y, _ = _tri(rng)
    return lambda ax: ax.triplot(x, y, lw=0.3)


def bar3d(rng):
    x, y = np.indices((20, 20)).reshape(2, -1)
    h = rng.uniform(size=x.size)
    return lambda ax: ax.bar3d(x, y, 0, 0.8, 0.8, h)


def fill_between3d(rng):
    t = np.linspace(0, 4 * np.pi, 1_000)
    x, y, z = np.cos(t), np.sin(t), t / 10
    top = z + 0.2
    return lambda ax: ax.fill_between(x, y, z, x, y, top)


def plot3d(rng):
    t = np.linspace(0, 20 * np.pi, 100_000)
    x, y = np.cos(t), np.sin(t)
    return lambda ax: ax.plot(x, y, t)


def quiver3d(rng):
    xyz = rng.uniform(-1, 1, size=(3, 1_000))
    uvw = rng.normal(size=xyz.shape)
    return lambda ax: ax.quiver(*xyz, *uvw, length=0.1)


def scatter3d(rng):
    x, y, z = rng.normal(size=(3, 10_000))
    return lambda ax: ax.scatter(x, y, z, s=3, c=z)


def stem3d(rng):
    xyz = rng.uniform(size=(3, 1_000))
    return lambda ax: ax.stem(*xyz)


def _surface():
    x, y, _, _ = _field(80)
    return x, y, np.sin(4 * np.hypot(x, y))


def plot_surface(rng):
    xyz = _surface()
    return lambda ax: ax.plot_surface(*xyz, cmap="viridis", rstride=1, cstride=1)


def plot_trisurf(rng):
    xyz = _tri(rng, 2_000)
    return lambda ax: ax.plot_trisurf(*xyz, cmap="viridis")


def voxels(rng):
    x, y, z = np.indices((12, 12, 12)) - 5.5
    filled = x**2 + y**2 + z**2 < 35
    return lambda ax: ax.voxels(filled, edgecolors="k")


def plot_wireframe(rng):
    xyz = _surface()
    return lambda ax: ax.plot_wireframe(*xyz, rstride=1, cstride=1)


FLAT = (stairs, eventplot, ecdf, contour, barbs, quiver, streamplot,
        tricontour, tricontourf, tripcolor, triplot)
SPACE = (bar3d, fill_between3d, plot3d, quiver3d, scatter3d, stem3d, plot_surface,
         plot_trisurf, voxels, plot_wireframe)
CASES = {fn.__name__: fn for fn in (*FLAT, *SPACE)}
