# Vendored from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB), adapted for matplotlib_rs.
"""
Builtin colormaps, colormap handling utilities, and the `ScalarMappable` mixin.

.. seealso::

  :doc:`/gallery/color/colormap_reference` for a list of builtin colormaps.

  :ref:`colormap-manipulation` for examples of how to make
  colormaps.

  :ref:`colormaps` an in-depth discussion of choosing
  colormaps.

  :ref:`colormapnorms` for more details about data normalization.
"""

from collections.abc import Mapping

import matplotlib_rs as mpl
from . import _api, colors

# Builtin colormaps are constructed on first use, per name: importing this
# module (which happens for every ``import matplotlib``) must not build all
# ~180 colormaps or load their data tables (_cm, _cm_listed, _cm_bivar,
# _cm_multivar).  The name tables below fix the registry contents and order
# (listed, then datad, then aliases, then the reversed variants); they must
# be kept in sync with those data modules.
_LISTED_NAMES = ('magma', 'inferno', 'plasma', 'viridis', 'cividis',
                 'twilight', 'twilight_shifted', 'turbo', 'berlin',
                 'managua', 'vanimo')
_DATAD_NAMES = ('Blues', 'BrBG', 'BuGn', 'BuPu', 'CMRmap', 'GnBu', 'Greens',
                'Greys', 'OrRd', 'Oranges', 'PRGn', 'PiYG', 'PuBu', 'PuBuGn',
                'PuOr', 'PuRd', 'Purples', 'RdBu', 'RdGy', 'RdPu', 'RdYlBu',
                'RdYlGn', 'Reds', 'Spectral', 'Wistia', 'YlGn', 'YlGnBu',
                'YlOrBr', 'YlOrRd', 'afmhot', 'autumn', 'binary', 'bone',
                'brg', 'bwr', 'cool', 'coolwarm', 'copper', 'cubehelix',
                'flag', 'gist_earth', 'gist_gray', 'gist_heat', 'gist_ncar',
                'gist_rainbow', 'gist_stern', 'gist_yarg', 'gnuplot',
                'gnuplot2', 'gray', 'hot', 'hsv', 'jet', 'nipy_spectral',
                'ocean', 'pink', 'prism', 'rainbow', 'seismic', 'spring',
                'summer', 'terrain', 'winter', 'Accent', 'okabe_ito', 'Dark2',
                'Paired', 'Pastel1', 'Pastel2', 'Set1', 'Set2', 'Set3',
                'tab10', 'tab20', 'tab20b', 'tab20c')
_ALIASES = {
    # alias -> original name
    'grey': 'gray',
    'gist_grey': 'gist_gray',
    'gist_yerg': 'gist_yarg',
    'Grays': 'Greys',
}
_BASE_NAMES = _LISTED_NAMES + _DATAD_NAMES + tuple(_ALIASES)
_BUILTIN_NAMES = _BASE_NAMES + tuple(name + '_r' for name in _BASE_NAMES)
_BUILTIN_SET = frozenset(_BUILTIN_NAMES)
_MULTIVAR_NAMES = ('2VarAddA', '2VarSubA', '3VarAddA')
_BIVAR_NAMES = ('BiPeak', 'BiOrangeBlue', 'BiCone')


def __getattr__(name):
    if name == 'ScalarMappable':
        from .colorizer import _ScalarMappable
        return _ScalarMappable
    if name in _BUILTIN_SET:
        # e.g. ``cm.viridis``; cache the copy in the module namespace so
        # repeated access returns the same object, as the eager
        # ``globals().update(_colormaps)`` did.
        value = _colormaps[name]
        globals()[name] = value
        return value
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | _BUILTIN_SET | {'ScalarMappable'})


_LUTSIZE = mpl.rcParams['image.lut']


def _make_builtin_cmap(name):
    """Construct the builtin colormap *name* (loading its data table)."""
    if name in _LISTED_NAMES:
        from . import _cm_listed
        return _cm_listed._get_cmap(name)
    if name in _DATAD_NAMES:
        from ._cm import datad
        spec = datad[name]
        # Precache the cmaps at a fixed lutsize..
        return (colors.LinearSegmentedColormap(name, spec, _LUTSIZE)
                if 'red' in spec else
                colors.ListedColormap(spec['listed'], name)
                if 'listed' in spec else
                colors.LinearSegmentedColormap.from_list(name, spec, _LUTSIZE))
    if name in _ALIASES:
        cmap = _make_builtin_cmap(_ALIASES[name]).copy()
        cmap.name = name
        return cmap
    if name.endswith('_r') and name[:-2] in _BASE_NAMES:
        return _make_builtin_cmap(name[:-2]).reversed()
    raise KeyError(name)


def _make_multivar_cmap(name):
    from ._cm_multivar import cmap_families
    return cmap_families[name]


def _make_bivar_cmap(name):
    from ._cm_bivar import cmaps
    return cmaps[name]


def _gen_cmap_registry():
    """
    Generate a dict mapping standard colormap names to standard colormaps, as
    well as the reversed colormaps.
    """
    return {name: _make_builtin_cmap(name) for name in _BUILTIN_NAMES}


class ColormapRegistry(Mapping):
    r"""
    Container for colormaps that are known to Matplotlib by name.

    The universal registry instance is `matplotlib.colormaps`. There should be
    no need for users to instantiate `.ColormapRegistry` themselves.

    Read access uses a dict-like interface mapping names to `.Colormap`\s::

        import matplotlib_rs as mpl
        cmap = mpl.colormaps['viridis']

    Returned `.Colormap`\s are copies, so that their modification does not
    change the global definition of the colormap.

    Additional colormaps can be added via `.ColormapRegistry.register`::

        mpl.colormaps.register(my_colormap)

    To get a list of all registered colormaps, you can do::

        from matplotlib_rs import colormaps
        list(colormaps)
    """
    def __init__(self, cmaps=None, *, _builtin_names=None, _factory=None):
        # With *_factory*, builtin colormaps are constructed on first access
        # and cached in ``_cmaps``; membership/iteration/length are answered
        # from *_builtin_names* without constructing anything.
        self._cmaps = {} if cmaps is None else cmaps
        self._builtin_cmaps = (tuple(_builtin_names)
                               if _builtin_names is not None
                               else tuple(self._cmaps))
        self._builtin_set = frozenset(self._builtin_cmaps)
        self._factory = _factory
        self._extra_names = [name for name in self._cmaps
                             if name not in self._builtin_set]

    def __contains__(self, item):
        return item in self._cmaps or item in self._builtin_set

    def __getitem__(self, item):
        if item not in self._cmaps and item in self._builtin_set \
                and self._factory is not None:
            self._cmaps[item] = self._factory(item)
        cmap = _api.getitem_checked(self._cmaps, colormap=item, _error_cls=KeyError)
        return cmap.copy()

    def __iter__(self):
        return iter([*self._builtin_cmaps, *self._extra_names])

    def __len__(self):
        return len(self._builtin_cmaps) + len(self._extra_names)

    def __str__(self):
        return ('ColormapRegistry; available colormaps:\n' +
                ', '.join(f"'{name}'" for name in self))

    def __call__(self):
        """
        Return a list of the registered colormap names.

        This exists only for backward-compatibility in `.pyplot` which had a
        ``plt.colormaps()`` method. The recommended way to get this list is
        now ``list(colormaps)``.
        """
        return list(self)

    def register(self, cmap, *, name=None, force=False):
        """
        Register a new colormap.

        The colormap name can then be used as a string argument to any ``cmap``
        parameter in Matplotlib. It is also available in ``pyplot.get_cmap``.

        The colormap registry stores a copy of the given colormap, so that
        future changes to the original colormap instance do not affect the
        registered colormap. Think of this as the registry taking a snapshot
        of the colormap at registration.

        Parameters
        ----------
        cmap : matplotlib.colors.Colormap
            The colormap to register.

        name : str, optional
            The name for the colormap. If not given, ``cmap.name`` is used.

        force : bool, default: False
            If False, a ValueError is raised if trying to overwrite an already
            registered name. True supports overwriting registered colormaps
            other than the builtin colormaps.
        """
        _api.check_isinstance(colors.Colormap, cmap=cmap)

        name = name or cmap.name
        if name in self:
            if not force:
                # don't allow registering an already existing cmap
                # unless explicitly asked to
                raise ValueError(
                    f'A colormap named "{name}" is already registered.')
            elif name in self._builtin_cmaps:
                # We don't allow overriding a builtin.
                raise ValueError("Re-registering the builtin cmap "
                                 f"{name!r} is not allowed.")

            # Warn that we are updating an already existing colormap
            _api.warn_external(f"Overwriting the cmap {name!r} "
                               "that was already in the registry.")

        if name not in self._builtin_set and name not in self._extra_names:
            self._extra_names.append(name)
        self._cmaps[name] = cmap.copy()
        # Someone may set the extremes of a builtin colormap and want to register it
        # with a different name for future lookups. The object would still have the
        # builtin name, so we should update it to the registered name
        if self._cmaps[name].name != name:
            self._cmaps[name].name = name

    def unregister(self, name):
        """
        Remove a colormap from the registry.

        You cannot remove built-in colormaps.

        If the named colormap is not registered, returns with no error, raises
        if you try to de-register a default colormap.

        .. warning::

            Colormap names are currently a shared namespace that may be used
            by multiple packages. Use `unregister` only if you know you
            have registered that name before. In particular, do not
            unregister just in case to clean the name before registering a
            new colormap.

        Parameters
        ----------
        name : str
            The name of the colormap to be removed.

        Raises
        ------
        ValueError
            If you try to remove a default built-in colormap.
        """
        if name in self._builtin_cmaps:
            raise ValueError(f"cannot unregister {name!r} which is a builtin "
                             "colormap.")
        self._cmaps.pop(name, None)
        if name in self._extra_names:
            self._extra_names.remove(name)

    def get_cmap(self, cmap):
        """
        Return a color map specified through *cmap*.

        Parameters
        ----------
        cmap : str or `~matplotlib.colors.Colormap` or None

            - if a `.Colormap`, return it
            - if a string, look it up in ``mpl.colormaps``
            - if None, return the Colormap defined in :rc:`image.cmap`

        Returns
        -------
        Colormap
        """
        # get the default color map
        if cmap is None:
            return self[mpl.rcParams["image.cmap"]]

        # if the user passed in a Colormap, simply return it
        if isinstance(cmap, colors.Colormap):
            return cmap
        if isinstance(cmap, str):
            _api.check_in_list(sorted(_colormaps), cmap=cmap)
            # otherwise, it must be a string so look it up
            return self[cmap]
        raise TypeError(
            'get_cmap expects None or an instance of a str or Colormap . ' +
            f'you passed {cmap!r} of type {type(cmap)}'
        )


# public access to the colormaps should be via `matplotlib.colormaps`. For now,
# we still create the registry here, but that should stay an implementation
# detail.
_colormaps = ColormapRegistry(_builtin_names=_BUILTIN_NAMES,
                              _factory=_make_builtin_cmap)

_multivar_colormaps = ColormapRegistry(_builtin_names=_MULTIVAR_NAMES,
                                       _factory=_make_multivar_cmap)

_bivar_colormaps = ColormapRegistry(_builtin_names=_BIVAR_NAMES,
                                    _factory=_make_bivar_cmap)
