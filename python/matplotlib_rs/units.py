# Vendored from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB), adapted for matplotlib_rs.
"""
The classes here provide support for using custom classes with
Matplotlib, e.g., those that do not expose the array interface but know
how to convert themselves to arrays.  It also supports classes with
units and units conversion.  Use cases include converters for custom
objects, e.g., a list of datetime objects, as well as for objects that
are unit aware.  We don't assume any particular units implementation;
rather a units implementation must register with the Registry converter
dictionary and provide a `ConversionInterface`.  For example,
here is a complete implementation which supports plotting with native
datetime objects::

    import matplotlib_rs.units as units
    import matplotlib_rs.dates as dates
    import matplotlib_rs.ticker as ticker
    import datetime

    class DateConverter(units.ConversionInterface):

        @staticmethod
        def convert(value, unit, axis):
            "Convert a datetime value to a scalar or array."
            return dates.date2num(value)

        @staticmethod
        def axisinfo(unit, axis):
            "Return major and minor tick locators and formatters."
            if unit != 'date':
                return None
            majloc = dates.AutoDateLocator()
            majfmt = dates.AutoDateFormatter(majloc)
            return units.AxisInfo(majloc=majloc, majfmt=majfmt, label='date')

        @staticmethod
        def default_units(x, axis):
            "Return the default unit for x or None."
            return 'date'

    # Finally we register our object type with the Matplotlib units registry.
    units.registry[datetime.date] = DateConverter()
"""

import datetime
import importlib
from numbers import Number
import sys

import numpy as np

from matplotlib_rs import cbook


def __getattr__(name):
    # ``Decimal`` used to be in the namespace as a side effect of the
    # top-level import; keep the attribute working without importing
    # the decimal module eagerly.
    if name == "Decimal":
        from decimal import Decimal
        globals()["Decimal"] = Decimal
        return Decimal
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_decimal(x):
    # A Decimal instance can only exist if decimal has been imported
    # (by user code creating it), so only consult it when loaded.
    decimal = sys.modules.get("decimal")
    return decimal is not None and isinstance(x, decimal.Decimal)


def _masked_array_module():
    # numpy.ma is only consulted if already loaded: masked arrays (and the
    # ma.masked singleton) cannot exist before user code imports numpy.ma,
    # so this avoids importing it for plain numeric data.
    return sys.modules.get("numpy.ma")


class ConversionError(TypeError):
    pass


def _is_natively_supported(x):
    """
    Return whether *x* is of a type that Matplotlib natively supports or an
    array of objects of such types.
    """
    # Matplotlib natively supports all number types except Decimal.
    if np.iterable(x):
        # Assume lists are homogeneous as other functions in unit system.
        ma = _masked_array_module()
        for thisx in x:
            if ma is not None and thisx is ma.masked:
                continue
            return isinstance(thisx, Number) and not _is_decimal(thisx)
    else:
        return isinstance(x, Number) and not _is_decimal(x)


class AxisInfo:
    """
    Information to support default axis labeling, tick labeling, and limits.

    An instance of this class must be returned by
    `ConversionInterface.axisinfo`.
    """
    def __init__(self, majloc=None, minloc=None,
                 majfmt=None, minfmt=None, label=None,
                 default_limits=None):
        """
        Parameters
        ----------
        majloc, minloc : Locator, optional
            Tick locators for the major and minor ticks.
        majfmt, minfmt : Formatter, optional
            Tick formatters for the major and minor ticks.
        label : str, optional
            The default axis label.
        default_limits : optional
            The default min and max limits of the axis if no data has
            been plotted.

        Notes
        -----
        If any of the above are ``None``, the axis will simply use the
        default value.
        """
        self.majloc = majloc
        self.minloc = minloc
        self.majfmt = majfmt
        self.minfmt = minfmt
        self.label = label
        self.default_limits = default_limits


class ConversionInterface:
    """
    The minimal interface for a converter to take custom data types (or
    sequences) and convert them to values Matplotlib can use.
    """

    @staticmethod
    def axisinfo(unit, axis):
        """Return an `.AxisInfo` for the axis with the specified units."""
        return None

    @staticmethod
    def default_units(x, axis):
        """Return the default unit for *x* or ``None`` for the given axis."""
        return None

    @staticmethod
    def convert(obj, unit, axis):
        """
        Convert *obj* using *unit* for the specified *axis*.

        If *obj* is a sequence, return the converted sequence.  The output must
        be a sequence of scalars that can be used by the numpy array layer.
        """
        return obj


class DecimalConverter(ConversionInterface):
    """Converter for decimal.Decimal data to float."""

    @staticmethod
    def convert(value, unit, axis):
        """
        Convert Decimals to floats.

        The *unit* and *axis* arguments are not used.

        Parameters
        ----------
        value : decimal.Decimal or iterable
            Decimal or list of Decimal need to be converted
        """
        if _is_decimal(value):
            return float(value)
        # value is Iterable[Decimal]
        elif (ma := _masked_array_module()) is not None and isinstance(
                value, ma.MaskedArray):
            return ma.asarray(value, dtype=float)
        else:
            return np.asarray(value, dtype=float)

    # axisinfo and default_units can be inherited as Decimals are Numbers.


class Registry(dict):
    """Register types with conversion interface."""

    def _ensure_decimal(self):
        # The Decimal converter registers itself once decimal is
        # loaded (Decimal data implies user code imported it), instead
        # of importing decimal at axes import time.
        decimal = sys.modules.get("decimal")
        if decimal is not None and not dict.__contains__(self, decimal.Decimal):
            dict.__setitem__(self, decimal.Decimal, DecimalConverter())

    def __getitem__(self, key):
        self._ensure_decimal()
        return dict.__getitem__(self, key)

    def __contains__(self, key):
        self._ensure_decimal()
        return dict.__contains__(self, key)

    def __iter__(self):
        self._ensure_decimal()
        return dict.__iter__(self)

    def __len__(self):
        self._ensure_decimal()
        return dict.__len__(self)

    def get(self, key, default=None):
        self._ensure_decimal()
        return dict.get(self, key, default)

    def keys(self):
        self._ensure_decimal()
        return dict.keys(self)

    def items(self):
        self._ensure_decimal()
        return dict.items(self)

    def values(self):
        self._ensure_decimal()
        return dict.values(self)

    def get_converter(self, x):
        """Get the converter interface instance for *x*, or None."""
        # The date and category converters register themselves when their
        # submodules are imported; import them on demand (instead of at
        # axes import time) when data of a matching type is seen.  Lists and
        # arrays recurse through their first element below, so checking the
        # scalar type here covers those cases too.
        self._ensure_decimal()
        if isinstance(x, (str, bytes, np.str_, np.bytes_)):
            if str not in self:
                importlib.import_module("matplotlib_rs.category")
        elif isinstance(x, (datetime.date, np.datetime64)):
            if datetime.date not in self:
                importlib.import_module("matplotlib_rs.dates")
        # Unpack in case of e.g. Pandas or xarray object
        x = cbook._unpack_to_numpy(x)

        if isinstance(x, np.ndarray):
            # In case x in a masked array, access the underlying data (only its
            # type matters).  If x is a regular ndarray, getdata() just returns
            # the array itself.
            ma = _masked_array_module()
            x = (ma.getdata(x) if ma is not None else x).ravel()
            # If there are no elements in x, infer the units from its dtype
            if not x.size:
                return self.get_converter(np.array([0], dtype=x.dtype))
        for cls in type(x).__mro__:  # Look up in the cache.
            try:
                return self[cls]
            except KeyError:
                pass
        try:  # If cache lookup fails, look up based on first element...
            first = cbook._safe_first_finite(x)
        except (TypeError, StopIteration):
            pass
        else:
            # ... and avoid infinite recursion for pathological iterables for
            # which indexing returns instances of the same iterable class.
            if type(first) is not type(x):
                return self.get_converter(first)
        return None


registry = Registry()
