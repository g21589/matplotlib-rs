import numpy as np
from numpy import ma
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib import scale as mscale
from matplotlib import transforms as mtransforms
from matplotlib.ticker import FixedLocator, FuncFormatter


class MercatorScale(mscale.ScaleBase):
    # a scale making a new transform each time, which masks values
    name = "mercator_case"

    def __init__(self, axis, *, thresh=np.deg2rad(85), **kwargs):
        super().__init__(axis)
        self.thresh = thresh

    def get_transform(self):
        return self.Transform(self.thresh)

    def set_default_locators_and_formatters(self, axis):
        fmt = FuncFormatter(lambda x, pos=None: f"{np.degrees(x):.0f}\N{DEGREE SIGN}")
        axis.set(major_locator=FixedLocator(np.radians(range(-90, 90, 10))),
                 major_formatter=fmt, minor_formatter=fmt)

    def limit_range_for_scale(self, vmin, vmax, minpos):
        return max(vmin, -self.thresh), min(vmax, self.thresh)

    class Transform(mtransforms.Transform):
        input_dims = output_dims = 1

        def __init__(self, thresh):
            super().__init__()
            self.thresh = thresh

        def transform_non_affine(self, a):
            masked = ma.masked_where((a < -self.thresh) | (a > self.thresh), a)
            if masked.mask.any():
                return ma.log(np.abs(ma.tan(masked) + 1 / ma.cos(masked)))
            return np.log(np.abs(np.tan(a) + 1 / np.cos(a)))

        def inverted(self):
            return MercatorScale.Inverted(self.thresh)

    class Inverted(mtransforms.Transform):
        input_dims = output_dims = 1

        def __init__(self, thresh):
            super().__init__()
            self.thresh = thresh

        def transform_non_affine(self, a):
            return np.arctan(np.sinh(a))

        def inverted(self):
            return MercatorScale.Transform(self.thresh)


mscale.register_scale(MercatorScale)


class MidpointNormalize(colors.Normalize):
    # a norm without its own inverse: the colorbar takes a function scale
    def __init__(self, vmin=None, vmax=None, midpoint=None, clip=False):
        self.midpoint = midpoint
        super().__init__(vmin, vmax, clip)

    def __call__(self, value, clip=None):
        x, y = [self.vmin, self.midpoint, self.vmax], [0, 0.5, 1]
        return np.ma.masked_array(np.interp(value, x, y))


fig, axs = plt.subplots(1, 2, figsize=(10, 4))
t = np.arange(-180.0, 180.0, 0.1)
axs[0].plot(t, np.radians(t) / 2., "-", lw=2)
axs[0].set_yscale("mercator_case")
axs[0].grid(True)

N = 100
X, Y = np.mgrid[-3:3:complex(0, N), -2:2:complex(0, N)]
Z = (5 * np.exp(-X**2 - Y**2) - np.exp(-(X - 1)**2 - (Y - 1)**2)) * 2
pcm = axs[1].pcolormesh(X, Y, Z, cmap="RdBu_r", shading="nearest",
                        norm=MidpointNormalize(midpoint=0))
# (its end ticks are outside the view, at the ends of the norm's scale)
fig.colorbar(pcm, ax=axs[1], extend="both", shrink=0.5, label="Custom norm")
fig.savefig("custom_scale_norm.png")
