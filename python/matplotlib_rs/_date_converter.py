"""
The unit converter for dates that importing `matplotlib.dates` registers.

`matplotlib.axes` imports it to register the converter: with it here,
plotting does not import `matplotlib.dates` (and dateutil), which take long to
import, until a converter for dates is used.  `matplotlib.dates` exports it.
"""

import datetime

import numpy as np

import matplotlib_rs as mpl
from matplotlib_rs import units


class _SwitchableDateConverter:
    """
    Helper converter-like object that generates and dispatches to
    temporary ConciseDateConverter or DateConverter instances based on
    :rc:`date.converter` and :rc:`date.interval_multiples`.
    """

    @staticmethod
    def _get_converter():
        from matplotlib_rs.dates import ConciseDateConverter, DateConverter
        converter_cls = {
            "concise": ConciseDateConverter, "auto": DateConverter}[
                mpl.rcParams["date.converter"]]
        interval_multiples = mpl.rcParams["date.interval_multiples"]
        return converter_cls(interval_multiples=interval_multiples)

    def axisinfo(self, *args, **kwargs):
        return self._get_converter().axisinfo(*args, **kwargs)

    def default_units(self, *args, **kwargs):
        return self._get_converter().default_units(*args, **kwargs)

    def convert(self, *args, **kwargs):
        return self._get_converter().convert(*args, **kwargs)


# It is matplotlib.dates' class (and pickles as one).
_SwitchableDateConverter.__module__ = "matplotlib_rs.dates"


units.registry[np.datetime64] = \
    units.registry[datetime.date] = \
    units.registry[datetime.datetime] = \
    _SwitchableDateConverter()
