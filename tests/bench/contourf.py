"""Time filled contours: creating them, and drawing them on an Agg canvas.

    PYTHONPATH=python python tests/bench/contourf.py rs|mpl [repeats]

Prints, for each case, the best and the median time of `contourf` and of a
draw of the contour set alone, and a hash of the canvas (equal hashes: equal
pixels).
"""
import hashlib
import statistics
import sys
import time

import numpy as np


def field(n, noise, seed=0):
    t = np.linspace(-3, 3, n)
    x, y = np.meshgrid(t, t)
    z = np.sin(3 * x) * np.cos(2 * y)
    return x, y, z + noise * np.random.default_rng(seed).normal(size=z.shape)


CASES = {
    # name: (grid points per side, noise, contourf arguments)
    "smooth 200": (200, 0, {"levels": 20}),
    "smooth 1000": (1000, 0, {"levels": 20}),
    "noisy 200": (200, 0.05, {"levels": 20}),
    "noisy 500": (500, 0.05, {"levels": 20}),
    "noisy 1000": (1000, 0.05, {"levels": 20}),
    "noisy 500 antialiased": (500, 0.05, {"levels": 20, "antialiased": True}),
    "noisy 500 alpha": (500, 0.05, {"levels": 20, "alpha": 0.5}),
    "noisy 500 hatched": (500, 0.05, {"levels": 4, "hatches": ["/", None, "x"]}),
}


def main(which, repeats):
    if which == "rs":
        import matplotlib_rs
        matplotlib_rs.install()
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    print(f"{'case':24}{'contourf ms':>18}{'draw ms':>18}  canvas")
    for name, (n, noise, kwargs) in CASES.items():
        xyz = field(n, noise)
        build, draw = [], []
        for _ in range(repeats):
            fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
            t0 = time.perf_counter()
            cs = ax.contourf(*xyz, **kwargs)
            t1 = time.perf_counter()
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            renderer.clear()
            t2 = time.perf_counter()
            cs.draw(renderer)
            t3 = time.perf_counter()
            build.append(1e3 * (t1 - t0))
            draw.append(1e3 * (t3 - t2))
            digest = hashlib.sha256(fig.canvas.buffer_rgba()).hexdigest()[:12]
            plt.close(fig)
        times = "".join(f"{min(t):9.2f}{statistics.median(t):9.2f}" for t in (build, draw))
        print(f"{name:24}{times}  {digest}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 9)
