# Vendored from matplotlib 3.11 (see licenses/LICENSE_MATPLOTLIB), adapted for matplotlib_rs.
"""
A module for finding, managing, and using fonts across platforms.

This module provides a single `FontManager` instance, ``fontManager``, that can
be shared across backends and platforms.  The `findfont`
function returns the best TrueType (TTF) font file in the local or
system font path that matches the specified `FontProperties`
instance.  The `FontManager` also handles Adobe Font Metrics
(AFM) font files for use by the PostScript backend.
The `FontManager.addfont` function adds a custom font from a file without
installing it into your operating system.

The design is based on the `W3C Cascading Style Sheet, Level 1 (CSS1)
font specification <http://www.w3.org/TR/1998/REC-CSS2-19980512/>`_.
Future versions may implement the Level 2 or 2.1 specifications.
"""

# KNOWN ISSUES
#
#   - documentation
#   - font variant is untested
#   - font stretch is incomplete
#   - font size is incomplete
#   - default font algorithm needs improvement and testing
#   - setWeights function needs improvement
#   - 'light' is an invalid weight value, remove it.

from __future__ import annotations

from binascii import b2a_base64 as _b2a_base64
import dataclasses
from functools import cache, lru_cache
import functools
from io import BytesIO
from numbers import Integral
import os
import re
import sys
import _thread

import matplotlib_rs as mpl
from . import _api, cbook
from . import _mplrs
from .rcsetup import _validators

_log = _api._get_logger(__name__)


def __getattr__(name):
    # ft2font is imported on first use (get_font, font scanning, or
    # attribute access here), not at import time.
    if name == "ft2font":
        from . import ft2font
        globals()["ft2font"] = ft2font
        return ft2font
    # Accidental namespace attributes from former top-level imports.
    if name in ("json", "plistlib", "subprocess"):
        import importlib
        value = importlib.import_module(name)
        globals()[name] = value
        return value
    if name == "Path":
        from pathlib import Path
        globals()["Path"] = Path
        return Path
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# The rcParams `FontManager.findfont` adds to its cache key.
_RS_FONT_RC_KEYS = tuple(f"font.{key}" for key in [
    "family", "style", "variant", "weight", "stretch", "size",
    "serif", "sans-serif", "cursive", "fantasy", "monospace"])

font_scalings = {
    'xx-small': 0.579,
    'x-small':  0.694,
    'small':    0.833,
    'medium':   1.0,
    'large':    1.200,
    'x-large':  1.440,
    'xx-large': 1.728,
    'larger':   1.2,
    'smaller':  0.833,
    None:       1.0,
}
stretch_dict = {
    'ultra-condensed': 100,
    'extra-condensed': 200,
    'condensed':       300,
    'semi-condensed':  400,
    'normal':          500,
    'semi-expanded':   600,
    'semi-extended':   600,
    'expanded':        700,
    'extended':        700,
    'extra-expanded':  800,
    'extra-extended':  800,
    'ultra-expanded':  900,
    'ultra-extended':  900,
}
weight_dict = {
    'ultralight': 100,
    'light':      200,
    'normal':     400,
    'regular':    400,
    'book':       400,
    'medium':     500,
    'roman':      500,
    'semibold':   600,
    'demibold':   600,
    'demi':       600,
    'bold':       700,
    'heavy':      800,
    'extra bold': 800,
    'black':      900,
}
_weight_regexes = [
    # From fontconfig's FcFreeTypeQueryFaceInternal; not the same as
    # weight_dict!
    ("thin", 100),
    ("extralight", 200),
    ("ultralight", 200),
    ("demilight", 350),
    ("semilight", 350),
    ("light", 300),  # Needs to come *after* demi/semilight!
    ("book", 380),
    ("regular", 400),
    ("normal", 400),
    ("medium", 500),
    ("demibold", 600),
    ("demi", 600),
    ("semibold", 600),
    ("extrabold", 800),
    ("superbold", 800),
    ("ultrabold", 800),
    ("bold", 700),  # Needs to come *after* extra/super/ultrabold!
    ("ultrablack", 1000),
    ("superblack", 1000),
    ("extrablack", 1000),
    (r"\bultra", 1000),
    ("black", 900),  # Needs to come *after* ultra/super/extrablack!
    ("heavy", 900),
]
font_family_aliases = {
    'serif',
    'sans-serif',
    'sans serif',
    'cursive',
    'fantasy',
    'monospace',
    'sans',
}

# OS Font paths
_HOME = os.path.expanduser("~")
if _HOME == "~":
    _HOME = os.devnull  # Just an arbitrary path with no children.
MSFolders = \
    r'Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders'
MSFontDirectories = [
    r'SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts',
    r'SOFTWARE\Microsoft\Windows\CurrentVersion\Fonts']
MSUserFontDirectories = [
    os.path.join(_HOME, 'AppData', 'Local', 'Microsoft', 'Windows',
                 'Fonts'),
    os.path.join(_HOME, 'AppData', 'Roaming', 'Microsoft', 'Windows',
                 'Fonts'),
]
X11FontDirectories = [
    # an old standard installation point
    "/usr/X11R6/lib/X11/fonts/TTF/",
    "/usr/X11/lib/X11/fonts",
    # here is the new standard location for fonts
    "/usr/share/fonts/",
    # documented as a good place to install new fonts
    "/usr/local/share/fonts/",
    # common application, not really useful
    "/usr/lib/openoffice/share/fonts/truetype/",
    # user fonts
    os.path.join(os.environ.get('XDG_DATA_HOME')
                 or os.path.join(_HOME, ".local", "share"), "fonts"),
    os.path.join(_HOME, ".fonts"),
]
OSXFontDirectories = [
    "/Library/Fonts/",
    "/Network/Library/Fonts/",
    "/System/Library/Fonts/",
    # fonts installed via MacPorts
    "/opt/local/share/fonts",
    # user fonts
    os.path.join(_HOME, "Library", "Fonts"),
]


def _normalize_weight(weight):
    return weight if isinstance(weight, Integral) else weight_dict[weight]


def get_fontext_synonyms(fontext):
    """
    Return a list of file extensions that are synonyms for
    the given file extension *fileext*.
    """
    return {
        'afm': ['afm'],
        'otf': ['otf', 'ttc', 'ttf'],
        'ttc': ['otf', 'ttc', 'ttf'],
        'ttf': ['otf', 'ttc', 'ttf'],
    }[fontext]


def list_fonts(directory, extensions):
    """
    Return a list of all fonts matching any of the extensions, found
    recursively under the directory.
    """
    extensions = ["." + ext for ext in extensions]
    return [os.path.join(dirpath, filename)
            # os.walk ignores access errors, unlike Path.glob.
            for dirpath, _, filenames in os.walk(directory)
            for filename in filenames
            if os.path.splitext(filename)[1].lower() in extensions]


def win32FontDirectory():
    r"""
    Return the user-specified font directory for Win32.  This is
    looked up from the registry key ::

      \\HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders\Fonts

    If the key is not found, ``%WINDIR%\Fonts`` will be returned.
    """  # noqa: E501
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, MSFolders) as user:
            return winreg.QueryValueEx(user, 'Fonts')[0]
    except OSError:
        return os.path.join(os.environ['WINDIR'], 'Fonts')


def _get_win32_installed_fonts():
    """List the font paths known to the Windows registry."""
    import winreg
    items = set()
    # Search and resolve fonts listed in the registry.
    for domain, base_dirs in [
            (winreg.HKEY_LOCAL_MACHINE, [win32FontDirectory()]),  # System.
            (winreg.HKEY_CURRENT_USER, MSUserFontDirectories),  # User.
    ]:
        for base_dir in base_dirs:
            for reg_path in MSFontDirectories:
                try:
                    with winreg.OpenKey(domain, reg_path) as local:
                        for j in range(winreg.QueryInfoKey(local)[1]):
                            # value may contain the filename of the font or its
                            # absolute path.
                            key, value, tp = winreg.EnumValue(local, j)
                            if not isinstance(value, str):
                                continue
                            try:
                                # If value contains already an absolute path,
                                # then it is not changed further.
                                from pathlib import Path
                                path = Path(base_dir, value).resolve()
                            except RuntimeError:
                                # Don't fail with invalid entries.
                                continue
                            items.add(path)
                except (OSError, MemoryError):
                    continue
    return items


@cache
def _get_fontconfig_fonts():
    """Cache and list the font paths known to ``fc-list``."""
    import subprocess
    from pathlib import Path
    try:
        if b'--format' not in subprocess.check_output(['fc-list', '--help']):
            _log.warning(  # fontconfig 2.7 implemented --format.
                'Matplotlib needs fontconfig>=2.7 to query system fonts.')
            return []
        out = subprocess.check_output(['fc-list', '--format=%{file}\\n'])
    except (OSError, subprocess.CalledProcessError):
        return []
    return [Path(os.fsdecode(fname)) for fname in out.split(b'\n')]


@cache
def _get_macos_fonts():
    """Cache and list the font paths known to ``system_profiler SPFontsDataType``."""
    import plistlib
    import subprocess
    from pathlib import Path
    try:
        d, = plistlib.loads(
            subprocess.check_output(["system_profiler", "-xml", "SPFontsDataType"]))
    except (OSError, subprocess.CalledProcessError, plistlib.InvalidFileException):
        return []
    return [Path(entry["path"]) for entry in d["_items"]]


def findSystemFonts(fontpaths=None, fontext='ttf'):
    """
    Find fonts in a search path, system paths, or some other platform-specific method.

    Parameters
    ----------
    fontpaths : list of str, optional
        Search for fonts in these specified font paths. If no paths are given and the
        :envvar:`MPL_IGNORE_SYSTEM_FONTS` is not set, use a standard set of system
        paths, as well as the list of fonts tracked by fontconfig if fontconfig is
        installed and available.
    fontext : {'ttf', 'afm'}, default: 'ttf'
        If 'ttf', search for TrueType fonts; if 'afm', search for with AFM fonts.

    Returns
    -------
    list of str
        A list of file paths with fonts of the given type.
    """
    fontfiles = set()
    fontexts = get_fontext_synonyms(fontext)

    if fontpaths is None:
        if os.getenv('MPL_IGNORE_SYSTEM_FONTS'):
            installed_fonts = []
            fontpaths = []
        elif sys.platform == 'win32':
            installed_fonts = _get_win32_installed_fonts()
            fontpaths = []
        elif sys.platform == 'emscripten':
            installed_fonts = []
            fontpaths = []
        else:
            installed_fonts = _get_fontconfig_fonts()
            if sys.platform == 'darwin':
                installed_fonts += _get_macos_fonts()
                fontpaths = [*X11FontDirectories, *OSXFontDirectories]
            else:
                fontpaths = X11FontDirectories
        fontfiles.update(str(path) for path in installed_fonts
                         if path.suffix.lower()[1:] in fontexts)

    elif isinstance(fontpaths, str):
        fontpaths = [fontpaths]

    for path in fontpaths:
        fontfiles.update(map(os.path.abspath, list_fonts(path, fontexts)))

    return [fname for fname in fontfiles if os.path.exists(fname)]


# To maintain backwards-compatibility with the current code we need to continue to
# return a str. However to support indexing into the file we need to return both the
# path and the index. Thus, we sub-class str to maintain compatibility and extend it to
# carry the index.
#
# The other alternative would be to create a completely new API and deprecate the
# existing one. In this case, sub-classing str is the simpler and less-disruptive
# option.
class FontPath(str):
    """
    A class to describe a path to a font with a face index.

    Parameters
    ----------
    path : str
        The path to a font.
    face_index : int
        The face index in the font.
    """

    __match_args__ = ('path', 'face_index')

    def __new__(cls, path, face_index):
        ret = super().__new__(cls, path)
        ret._face_index = face_index
        return ret

    @property
    def path(self):
        """The path to a font."""
        return str(self)

    @property
    def face_index(self):
        """The face index in a font."""
        return self._face_index

    def _as_tuple(self):
        return (self.path, self.face_index)

    def __eq__(self, other):
        if isinstance(other, FontPath):
            return self._as_tuple() == other._as_tuple()
        return super().__eq__(other)

    def __ne__(self, other):
        return not (self == other)

    def __lt__(self, other):
        if isinstance(other, FontPath):
            return self._as_tuple() < other._as_tuple()
        return super().__lt__(other)

    def __gt__(self, other):
        return not (self == other or self < other)

    def __hash__(self):
        return hash(self._as_tuple())

    def __repr__(self):
        return f'FontPath{self._as_tuple()}'


@dataclasses.dataclass(frozen=True)
class FontEntry:
    """
    A class for storing Font properties.

    It is used when populating the font lookup dictionary.
    """

    fname: str = ''
    index: int = 0
    name: str = ''
    style: str = 'normal'
    variant: str = 'normal'
    weight: str | int = 'normal'
    stretch: str = 'normal'
    size: str = 'medium'

    def _repr_html_(self) -> str:
        png_stream = self._repr_png_()
        png_b64 = _b2a_base64(png_stream, newline=False).decode()
        return f"<img src=\"data:image/png;base64, {png_b64}\" />"

    def _repr_png_(self) -> bytes:
        from .figure import Figure  # Circular import.
        fig = Figure()
        if self.fname != '':
            from pathlib import Path
            font_path = Path(self.fname)
        else:
            font_path = None
        fig.text(0, 0, self.name, font=font_path)
        with BytesIO() as buf:
            fig.savefig(buf, bbox_inches='tight', transparent=True)
            return buf.getvalue()


def ttfFontProperty(font):
    """
    Extract information from a TrueType font file.

    Parameters
    ----------
    font : `.FT2Font`
        The TrueType font file from which information will be extracted.

    Returns
    -------
    `FontEntry`
        The extracted font properties.

    """
    from . import ft2font
    name = font.family_name

    #  Styles are: italic, oblique, and normal (default)

    sfnt = font.get_sfnt()
    mac_key = (1,  # platform: macintosh
               0,  # id: roman
               0)  # langid: english
    ms_key = (3,  # platform: microsoft
              1,  # id: unicode_cs
              0x0409)  # langid: english_united_states

    # These tables are actually mac_roman-encoded, but mac_roman support may be
    # missing in some alternative Python implementations and we are only going
    # to look for ASCII substrings, where any ASCII-compatible encoding works
    # - or big-endian UTF-16, since important Microsoft fonts use that.
    sfnt2 = (sfnt.get((*mac_key, 2), b'').decode('latin-1').lower() or
             sfnt.get((*ms_key, 2), b'').decode('utf_16_be').lower())
    sfnt4 = (sfnt.get((*mac_key, 4), b'').decode('latin-1').lower() or
             sfnt.get((*ms_key, 4), b'').decode('utf_16_be').lower())

    if sfnt4.find('oblique') >= 0:
        style = 'oblique'
    elif sfnt4.find('italic') >= 0:
        style = 'italic'
    elif sfnt2.find('regular') >= 0:
        style = 'normal'
    elif ft2font.StyleFlags.ITALIC in font.style_flags:
        style = 'italic'
    else:
        style = 'normal'

    #  Variants are: small-caps and normal (default)

    #  !!!!  Untested
    if name.lower() in ['capitals', 'small-caps']:
        variant = 'small-caps'
    else:
        variant = 'normal'

    # The weight-guessing algorithm is directly translated from fontconfig
    # 2.13.1's FcFreeTypeQueryFaceInternal (fcfreetype.c).
    wws_subfamily = 22
    typographic_subfamily = 16
    font_subfamily = 2
    styles = [
        sfnt.get((*mac_key, wws_subfamily), b'').decode('latin-1'),
        sfnt.get((*mac_key, typographic_subfamily), b'').decode('latin-1'),
        sfnt.get((*mac_key, font_subfamily), b'').decode('latin-1'),
        sfnt.get((*ms_key, wws_subfamily), b'').decode('utf-16-be'),
        sfnt.get((*ms_key, typographic_subfamily), b'').decode('utf-16-be'),
        sfnt.get((*ms_key, font_subfamily), b'').decode('utf-16-be'),
    ]
    styles = [*filter(None, styles)] or [font.style_name]

    def get_weight():  # From fontconfig's FcFreeTypeQueryFaceInternal.
        # OS/2 table weight.
        os2 = font.get_sfnt_table("OS/2")
        if os2 and os2["version"] != 0xffff:
            return os2["usWeightClass"]
        # PostScript font info weight.
        try:
            ps_font_info_weight = (
                font.get_ps_font_info()["weight"].replace(" ", "") or "")
        except ValueError:
            pass
        else:
            for regex, weight in _weight_regexes:
                if re.fullmatch(regex, ps_font_info_weight, re.I):
                    return weight
        # Style name weight.
        for style in styles:
            style = style.replace(" ", "")
            for regex, weight in _weight_regexes:
                if re.search(regex, style, re.I):
                    return weight
        if ft2font.StyleFlags.BOLD in font.style_flags:
            return 700  # "bold"
        return 500  # "medium", not "regular"!

    weight = int(get_weight())

    #  Stretch can be absolute and relative
    #  Absolute stretches are: ultra-condensed, extra-condensed, condensed,
    #    semi-condensed, normal, semi-expanded, expanded, extra-expanded,
    #    and ultra-expanded.
    #  Relative stretches are: wider, narrower
    #  Child value is: inherit

    if any(word in sfnt4 for word in ['narrow', 'condensed', 'cond']):
        stretch = 'condensed'
    elif 'demi cond' in sfnt4:
        stretch = 'semi-condensed'
    elif any(word in sfnt4 for word in ['wide', 'expanded', 'extended']):
        stretch = 'expanded'
    else:
        stretch = 'normal'

    #  Sizes can be absolute and relative.
    #  Absolute sizes are: xx-small, x-small, small, medium, large, x-large,
    #    and xx-large.
    #  Relative sizes are: larger, smaller
    #  Length value is an absolute font size, e.g., 12pt
    #  Percentage values are in 'em's.  Most robust specification.

    if not font.scalable:
        raise NotImplementedError("Non-scalable fonts are not supported")
    size = 'scalable'

    return FontEntry(font.fname, font.face_index, name,
                     style, variant, weight, stretch, size)


def _get_font_alt_names(font, primary_name):
    """
    Return ``(name, weight)`` pairs for alternate family names of *font*.

    A font file can advertise its family name in several places.  FreeType
    exposes ``font.family_name``, which is typically derived from the
    Macintosh-platform Name ID 1 entry.  However, other entries may carry
    different (equally valid) names that users reasonably expect to work:

    - **Name ID 1, other platform** — some fonts store a different family name
      on the Microsoft platform than on the Macintosh platform.
    - **Name ID 16** — "Typographic Family" (a.k.a. preferred family): groups
      more than the traditional four styles under one name.
    - **Name ID 21** — "WWS Family": an even narrower grouping used by some
      fonts (weight/width/slope only).

    Each name is paired with a weight derived from the corresponding subfamily
    entry on the *same* platform.  This ensures that the weight of the alternate entry
    reflects the font's role *within that named family* rather than its absolute
    typographic weight.

    Parameters
    ----------
    font : `.FT2Font`
    primary_name : str
        The family name already extracted from the font (``font.family_name``).

    Returns
    -------
    list of (str, int)
        ``(alternate_family_name, weight)`` pairs, not including *primary_name*.
    """
    try:
        sfnt = font.get_sfnt()
    except ValueError:
        return []

    mac_key = (1,  # platform: macintosh
               0,  # id: roman
               0)  # langid: english
    ms_key = (3,   # platform: microsoft
              1,   # id: unicode_cs
              0x0409)  # langid: english_united_states

    seen = {primary_name}
    result = []

    def _weight_from_subfam(subfam):
        subfam = subfam.replace(" ", "")
        for regex, weight in _weight_regexes:
            if re.search(regex, subfam, re.I):
                return weight
        return 400  # "Regular" or unrecognised

    def _try_add(name, subfam):
        name = name.strip()
        if not name or name in seen:
            return
        seen.add(name)
        result.append((name, _weight_from_subfam(subfam.strip())))

    # Each family-name ID is paired with its corresponding subfamily ID on the
    # same platform: (family_id, subfamily_id).
    for fam_id, subfam_id in ((1, 2), (16, 17), (21, 22)):
        _try_add(
            sfnt.get((*mac_key, fam_id), b'').decode('latin-1'),
            sfnt.get((*mac_key, subfam_id), b'').decode('latin-1'),
        )
        _try_add(
            sfnt.get((*ms_key, fam_id), b'').decode('utf-16-be'),
            sfnt.get((*ms_key, subfam_id), b'').decode('utf-16-be'),
        )

    return result


def afmFontProperty(fontpath, font):
    """
    Extract information from an AFM font file.

    Parameters
    ----------
    fontpath : str
        The filename corresponding to *font*.
    font : AFM
        The AFM font file from which information will be extracted.

    Returns
    -------
    `FontEntry`
        The extracted font properties.
    """

    name = font.get_familyname()
    fontname = font.get_fontname().lower()

    #  Styles are: italic, oblique, and normal (default)

    if font.get_angle() != 0 or 'italic' in name.lower():
        style = 'italic'
    elif 'oblique' in name.lower():
        style = 'oblique'
    else:
        style = 'normal'

    #  Variants are: small-caps and normal (default)

    # !!!!  Untested
    if name.lower() in ['capitals', 'small-caps']:
        variant = 'small-caps'
    else:
        variant = 'normal'

    weight = font.get_weight().lower()
    if weight not in weight_dict:
        weight = 'normal'

    #  Stretch can be absolute and relative
    #  Absolute stretches are: ultra-condensed, extra-condensed, condensed,
    #    semi-condensed, normal, semi-expanded, expanded, extra-expanded,
    #    and ultra-expanded.
    #  Relative stretches are: wider, narrower
    #  Child value is: inherit
    if 'demi cond' in fontname:
        stretch = 'semi-condensed'
    elif any(word in fontname for word in ['narrow', 'cond']):
        stretch = 'condensed'
    elif any(word in fontname for word in ['wide', 'expanded', 'extended']):
        stretch = 'expanded'
    else:
        stretch = 'normal'

    #  Sizes can be absolute and relative.
    #  Absolute sizes are: xx-small, x-small, small, medium, large, x-large,
    #    and xx-large.
    #  Relative sizes are: larger, smaller
    #  Length value is an absolute font size, e.g., 12pt
    #  Percentage values are in 'em's.  Most robust specification.

    #  All AFM fonts are apparently scalable.

    size = 'scalable'

    return FontEntry(fontpath, 0, name, style, variant, weight, stretch, size)


def _cleanup_fontproperties_init(init_method):
    """
    A decorator to limit the call signature to a single positional argument
    or alternatively only keyword arguments.

    We still accept but deprecate all other call signatures.

    When the deprecation expires we can switch the signature to::

        __init__(self, pattern=None, /, *, family=None, style=None, ...)

    plus a runtime check that pattern is not used alongside with the
    keyword arguments. This results eventually in the two possible
    call signatures::

        FontProperties(pattern)
        FontProperties(family=..., size=..., ...)

    """
    @functools.wraps(init_method)
    def wrapper(self, *args, **kwargs):
        # multiple args with at least some positional ones
        if len(args) > 1 or len(args) == 1 and kwargs:
            # Note: Both cases were previously handled as individual properties.
            # Therefore, we do not mention the case of font properties here.
            _api.warn_deprecated(
                "3.10",
                message="Passing individual properties to FontProperties() "
                        "positionally was deprecated in Matplotlib %(since)s and "
                        "will be removed in %(removal)s. Please pass all properties "
                        "via keyword arguments."
            )
        # single non-string arg -> clearly a family not a pattern
        if len(args) == 1 and not kwargs and not cbook.is_scalar_or_string(args[0]):
            # Case font-family list passed as single argument
            _api.warn_deprecated(
                "3.10",
                message="Passing family as positional argument to FontProperties() "
                        "was deprecated in Matplotlib %(since)s and will be removed "
                        "in %(removal)s. Please pass family names as keyword"
                        "argument."
            )
        # Note on single string arg:
        # This has been interpreted as pattern so far. We are already raising if a
        # non-pattern compatible family string was given. Therefore, we do not need
        # to warn for this case.
        return init_method(self, *args, **kwargs)

    return wrapper


class FontProperties:
    """
    A class for storing and manipulating font properties.

    The font properties are the six properties described in the
    `W3C Cascading Style Sheet, Level 1
    <http://www.w3.org/TR/1998/REC-CSS2-19980512/>`_ font
    specification and *math_fontfamily* for math fonts:

    - family: A list of font names in decreasing order of priority.
      The items may include a generic font family name, either 'sans-serif',
      'serif', 'cursive', 'fantasy', or 'monospace'.  In that case, the actual
      font to be used will be looked up from the associated rcParam during the
      search process in `.findfont`. Default: :rc:`font.family`

    - style: Either 'normal', 'italic' or 'oblique'.
      Default: :rc:`font.style`

    - variant: Either 'normal' or 'small-caps'.
      Default: :rc:`font.variant`

    - stretch: A numeric value in the range 0-1000 or one of
      'ultra-condensed', 'extra-condensed', 'condensed',
      'semi-condensed', 'normal', 'semi-expanded', 'expanded',
      'extra-expanded' or 'ultra-expanded'. Default: :rc:`font.stretch`

    - weight: A numeric value in the range 0-1000 or one of
      'ultralight', 'light', 'normal', 'regular', 'book', 'medium',
      'roman', 'semibold', 'demibold', 'demi', 'bold', 'heavy',
      'extra bold', 'black'. Default: :rc:`font.weight`

    - size: Either a relative value of 'xx-small', 'x-small',
      'small', 'medium', 'large', 'x-large', 'xx-large' or an
      absolute font size, e.g., 10. Default: :rc:`font.size`

    - math_fontfamily: The family of fonts used to render math text.
      Supported values are: 'dejavusans', 'dejavuserif', 'cm',
      'stix', 'stixsans' and 'custom'. Default: :rc:`mathtext.fontset`

    Alternatively, a font may be specified using the absolute path to a font
    file, by using the *fname* kwarg.  However, in this case, it is typically
    simpler to just pass the path (as a `pathlib.Path`, not a `str`) to the
    *font* kwarg of the `.Text` object.

    The preferred usage of font sizes is to use the relative values,
    e.g.,  'large', instead of absolute font sizes, e.g., 12.  This
    approach allows all text sizes to be made larger or smaller based
    on the font manager's default font size.

    This class accepts a single positional string as fontconfig_ pattern_,
    or alternatively individual properties as keyword arguments::

        FontProperties(pattern)
        FontProperties(*, family=None, style=None, variant=None, ...)

    This support does not depend on fontconfig; we are merely borrowing its
    pattern syntax for use here.

    .. _fontconfig: https://www.freedesktop.org/wiki/Software/fontconfig/
    .. _pattern:
       https://www.freedesktop.org/software/fontconfig/fontconfig-user.html

    Note that Matplotlib's internal font manager and fontconfig use a
    different algorithm to lookup fonts, so the results of the same pattern
    may be different in Matplotlib than in other applications that use
    fontconfig.
    """

    @_cleanup_fontproperties_init
    def __init__(self, family=None, style=None, variant=None, weight=None,
                 stretch=None, size=None,
                 fname=None,  # if set, it's a hardcoded filename to use
                 math_fontfamily=None):
        if (family is None and style is None and variant is None
                and weight is None and stretch is None and size is None
                and fname is None and math_fontfamily is None):
            # All defaults: assign the rcParams values directly, in
            # the same order and with the same conversions the
            # setters below would apply.  rcParams values are
            # validated when set, so the setters' checks cannot fail
            # here; the conversions are kept for exactness.
            get_rc = mpl.rcParams._get
            family = get_rc('font.family')
            self._family = ((family,) if isinstance(family, str)
                            else tuple(family))
            self._slant = get_rc('font.style')
            self._variant = get_rc('font.variant')
            weight = get_rc('font.weight')
            self._weight = (weight if weight in weight_dict
                            else int(weight))
            stretch = get_rc('font.stretch')
            self._stretch = (stretch if stretch in stretch_dict
                             else int(stretch))
            self._file = None
            size = get_rc('font.size')
            try:
                size = float(size)
            except ValueError:
                size = (font_scalings[size]
                        * FontManager.get_default_size())
            self._size = 1.0 if size < 1.0 else size
            self._math_fontfamily = get_rc('mathtext.fontset')
            return
        self.set_family(family)
        self.set_style(style)
        self.set_variant(variant)
        self.set_weight(weight)
        self.set_stretch(stretch)
        self.set_file(fname)
        self.set_size(size)
        self.set_math_fontfamily(math_fontfamily)
        # Treat family as a fontconfig pattern if it is the only parameter
        # provided.  Even in that case, call the other setters first to set
        # attributes not specified by the pattern to the rcParams defaults.
        if (isinstance(family, str)
                and style is None and variant is None and weight is None
                and stretch is None and size is None and fname is None):
            self.set_fontconfig_pattern(family)

    @classmethod
    def _from_any(cls, arg):
        """
        Generic constructor which can build a `.FontProperties` from any of the
        following:

        - a `.FontProperties`: it is passed through as is;
        - `None`: a `.FontProperties` using rc values is used;
        - an `os.PathLike`: it is used as path to the font file;
        - a `str`: it is parsed as a fontconfig pattern;
        - a `dict`: it is passed as ``**kwargs`` to `.FontProperties`.
        """
        if arg is None:
            return cls()
        elif isinstance(arg, cls):
            return arg
        elif isinstance(arg, os.PathLike):
            return cls(fname=arg)
        elif isinstance(arg, str):
            return cls(arg)
        else:
            return cls(**arg)

    def __hash__(self):
        return hash(tuple(self.__dict__.values()))

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __str__(self):
        return self.get_fontconfig_pattern()

    def get_family(self):
        """
        Return a list of individual font family names or generic family names.

        The font families or generic font families (which will be resolved
        from their respective rcParams when searching for a matching font) in
        the order of preference.
        """
        return list(self._family)

    def get_name(self):
        """
        Return the name of the font that best matches the font properties.
        """
        return get_font(findfont(self)).family_name

    def get_style(self):
        """
        Return the font style.  Values are: 'normal', 'italic' or 'oblique'.
        """
        return self._slant

    def get_variant(self):
        """
        Return the font variant.  Values are: 'normal' or 'small-caps'.
        """
        return self._variant

    def get_weight(self):
        """
        Get the font weight.  Options are: A numeric value in the
        range 0-1000 or one of 'light', 'normal', 'regular', 'book',
        'medium', 'roman', 'semibold', 'demibold', 'demi', 'bold',
        'heavy', 'extra bold', 'black'
        """
        return self._weight

    def get_stretch(self):
        """
        Return the font stretch or width.  Options are: 'ultra-condensed',
        'extra-condensed', 'condensed', 'semi-condensed', 'normal',
        'semi-expanded', 'expanded', 'extra-expanded', 'ultra-expanded'.
        """
        return self._stretch

    def get_size(self):
        """
        Return the font size.
        """
        return self._size

    def get_file(self):
        """
        Return the filename of the associated font.
        """
        return self._file

    def get_fontconfig_pattern(self):
        """
        Get a fontconfig_ pattern_ suitable for looking up the font as
        specified with fontconfig's ``fc-match`` utility.

        This support does not depend on fontconfig; we are merely borrowing its
        pattern syntax for use here.
        """
        from ._fontconfig_pattern import generate_fontconfig_pattern
        return generate_fontconfig_pattern(self)

    def set_family(self, family):
        """
        Change the font family.  Can be either an alias (generic name
        is CSS parlance), such as: 'serif', 'sans-serif', 'cursive',
        'fantasy', or 'monospace', a real font name or a list of real
        font names.  Real font names are not supported when
        :rc:`text.usetex` is `True`. Default: :rc:`font.family`
        """
        family = mpl._val_or_rc(family, 'font.family')
        if isinstance(family, str):
            family = (family,)
        self._family = tuple(family)

    def set_style(self, style):
        """
        Set the font style.

        Parameters
        ----------
        style : {'normal', 'italic', 'oblique'}, default: :rc:`font.style`
        """
        style = mpl._val_or_rc(style, 'font.style')
        _api.check_in_list(['normal', 'italic', 'oblique'], style=style)
        self._slant = style

    def set_variant(self, variant):
        """
        Set the font variant.

        Parameters
        ----------
        variant : {'normal', 'small-caps'}, default: :rc:`font.variant`
        """
        variant = mpl._val_or_rc(variant, 'font.variant')
        _api.check_in_list(['normal', 'small-caps'], variant=variant)
        self._variant = variant

    def set_weight(self, weight):
        """
        Set the font weight.

        Parameters
        ----------
        weight : int or {'ultralight', 'light', 'normal', 'regular', 'book', \
'medium', 'roman', 'semibold', 'demibold', 'demi', 'bold', 'heavy', \
'extra bold', 'black'}, default: :rc:`font.weight`
            If int, must be in the range  0-1000.
        """
        weight = mpl._val_or_rc(weight, 'font.weight')
        if weight in weight_dict:
            self._weight = weight
            return
        try:
            weight = int(weight)
        except ValueError:
            pass
        else:
            if 0 <= weight <= 1000:
                self._weight = weight
                return
        raise ValueError(f"{weight=} is invalid")

    def set_stretch(self, stretch):
        """
        Set the font stretch or width.

        Parameters
        ----------
        stretch : int or {'ultra-condensed', 'extra-condensed', 'condensed', \
'semi-condensed', 'normal', 'semi-expanded', 'expanded', 'extra-expanded', \
'ultra-expanded'}, default: :rc:`font.stretch`
            If int, must be in the range  0-1000.
        """
        stretch = mpl._val_or_rc(stretch, 'font.stretch')
        if stretch in stretch_dict:
            self._stretch = stretch
            return
        try:
            stretch = int(stretch)
        except ValueError:
            pass
        else:
            if 0 <= stretch <= 1000:
                self._stretch = stretch
                return
        raise ValueError(f"{stretch=} is invalid")

    def set_size(self, size):
        """
        Set the font size.

        Parameters
        ----------
        size : float or {'xx-small', 'x-small', 'small', 'medium', \
'large', 'x-large', 'xx-large'}, default: :rc:`font.size`
            If a float, the font size in points. The string values denote
            sizes relative to the default font size.
        """
        size = mpl._val_or_rc(size, 'font.size')
        try:
            size = float(size)
        except ValueError:
            try:
                scale = font_scalings[size]
            except KeyError as err:
                raise ValueError(
                    "Size is invalid. Valid font size are "
                    + ", ".join(map(str, font_scalings))) from err
            else:
                size = scale * FontManager.get_default_size()
        if size < 1.0:
            _log.info('Fontsize %1.2f < 1.0 pt not allowed by FreeType. '
                      'Setting fontsize = 1 pt', size)
            size = 1.0
        self._size = size

    def set_file(self, file):
        """
        Set the filename of the fontfile to use.  In this case, all
        other properties will be ignored.
        """
        self._file = os.fspath(file) if file is not None else None

    def set_fontconfig_pattern(self, pattern):
        """
        Set the properties by parsing a fontconfig_ *pattern*.

        This support does not depend on fontconfig; we are merely borrowing its
        pattern syntax for use here.
        """
        from ._fontconfig_pattern import parse_fontconfig_pattern
        for key, val in parse_fontconfig_pattern(pattern).items():
            if type(val) is list:
                getattr(self, "set_" + key)(val[0])
            else:
                getattr(self, "set_" + key)(val)

    def get_math_fontfamily(self):
        """
        Return the name of the font family used for math text.

        The default font is :rc:`mathtext.fontset`.
        """
        return self._math_fontfamily

    def set_math_fontfamily(self, fontfamily):
        """
        Set the font family for text in math mode.

        If not set explicitly, :rc:`mathtext.fontset` will be used.

        Parameters
        ----------
        fontfamily : str
            The name of the font family.

            Available font families are defined in the
            :ref:`default matplotlibrc file <customizing-with-matplotlibrc-files>`.

        See Also
        --------
        .text.Text.get_math_fontfamily
        """
        if fontfamily is None:
            fontfamily = mpl.rcParams['mathtext.fontset']
        else:
            valid_fonts = _validators['mathtext.fontset'].valid.values()
            # _check_in_list() Validates the parameter math_fontfamily as
            # if it were passed to rcParams['mathtext.fontset']
            _api.check_in_list(valid_fonts, math_fontfamily=fontfamily)
        self._math_fontfamily = fontfamily

    def __copy__(self):
        # Bypass __init__ for speed, since values are already validated
        new = FontProperties.__new__(FontProperties)
        new.__dict__.update(self.__dict__)
        return new

    def copy(self):
        """Return a copy of self."""
        return self.__copy__()

    # Aliases
    set_name = set_family
    get_slant = get_style
    set_slant = set_style
    get_size_in_points = get_size


def _json_encoder_class():
    import json

    class _JSONEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, FontManager):
                return dict(o.__dict__, __class__='FontManager')
            elif isinstance(o, FontEntry):
                d = dict(o.__dict__, __class__='FontEntry')
                try:
                    # Cache paths of fonts shipped with Matplotlib relative
                    # to the Matplotlib data path, which helps in the
                    # presence of venvs.
                    from pathlib import Path
                    d["fname"] = str(
                        Path(d["fname"]).relative_to(mpl.get_data_path()))
                except ValueError:
                    pass
                return d
            else:
                return super().default(o)

    return _JSONEncoder


def _json_decode(o):
    cls = o.pop('__class__', None)
    if cls is None:
        return o
    elif cls == 'FontManager':
        r = FontManager.__new__(FontManager)
        r.__dict__.update(o)
        return r
    elif cls == 'FontEntry':
        if not os.path.isabs(o['fname']):
            o['fname'] = os.path.join(mpl.get_data_path(), o['fname'])
        r = FontEntry(**o)
        return r
    else:
        raise ValueError("Don't know how to deserialize __class__=%s" % cls)


def json_dump(data, filename):
    """
    Dump `FontManager` *data* as JSON to the file named *filename*.

    See Also
    --------
    json_load

    Notes
    -----
    File paths that are children of the Matplotlib data path (typically, fonts
    shipped with Matplotlib) are stored relative to that data path (to remain
    valid across virtualenvs).

    This function temporarily locks the output file to prevent multiple
    processes from overwriting one another's output.
    """
    import json
    try:
        with cbook._lock_path(filename), open(filename, 'w') as fh:
            json.dump(data, fh, cls=_json_encoder_class(), indent=2)
    except OSError as e:
        _log.warning('Could not save font_manager cache %s', e)


def json_load(filename):
    """
    Load a `FontManager` from the JSON file named *filename*.

    See Also
    --------
    json_dump
    """
    import json
    with open(filename) as fh:
        return json.load(fh, object_hook=_json_decode)


class FontManager:
    """
    On import, the `FontManager` singleton instance creates a list of ttf and
    afm fonts and caches their `FontProperties`.  The `FontManager.findfont`
    method does a nearest neighbor search to find the font that most closely
    matches the specification.  If no good enough match is found, the default
    font is returned.

    Fonts added with the `FontManager.addfont` method will not persist in the
    cache; therefore, `addfont` will need to be called every time Matplotlib is
    imported. This method should only be used if and when a font cannot be
    installed on your operating system by other means.

    Notes
    -----
    The `FontManager.addfont` method must be called on the global `FontManager`
    instance.

    Example usage::

        import matplotlib_rs.pyplot as plt
        from matplotlib_rs import font_manager

        font_dirs = ["/resources/fonts"]  # The path to the custom font file.
        font_files = font_manager.findSystemFonts(fontpaths=font_dirs)

        for font_file in font_files:
            font_manager.fontManager.addfont(font_file)
    """
    # Increment this version number whenever the font cache data
    # format or behavior has changed and requires an existing font
    # cache files to be rebuilt.
    __version__ = 'mplrs-3'

    def __init__(self, size=None, weight='normal'):
        self._version = self.__version__

        self.__default_weight = weight
        self.default_size = size

        # Create list of font paths.
        paths = [os.path.join(mpl.get_data_path(), 'fonts', subdir)
                 for subdir in ['ttf', 'afm', 'pdfcorefonts']]
        _log.debug('font search path %s', paths)

        self.defaultFamily = {
            'ttf': 'DejaVu Sans',
            'afm': 'Helvetica'}

        self.afmlist = []
        self.ttflist = []

        # Delay the warning by 5s.
        try:
            import threading
            timer = threading.Timer(5, lambda: _log.warning(
                'Matplotlib is building the font cache; this may take a moment.'))
            timer.start()
        except RuntimeError:
            timer = None
        # addfont syncs the font list to Rust on every call; during this
        # bulk scan that would rebuild and resend a growing list of
        # thousands of fonts per file, so defer it to a single sync at
        # the end.
        self._defer_sync_rust = True
        try:
            for fontext in ["ttf"]:
                for path in [*sorted(findSystemFonts(paths, fontext=fontext)),
                             *sorted(findSystemFonts(fontext=fontext))]:
                    try:
                        self.addfont(path)
                    except OSError as exc:
                        _log.info("Failed to open font file %s: %s", path, exc)
                    except Exception as exc:
                        _log.info("Failed to extract font properties from %s: "
                                  "%s", path, exc)
        finally:
            del self._defer_sync_rust
            if timer:
                timer.cancel()
        self._sync_rust()

    def _sync_rust(self):
        # The cache loader builds this payload in the same loop that
        # creates the FontEntry objects; reuse it for the first sync
        # instead of walking ttflist again.  It is dropped here, so
        # later syncs (after addfont or other mutation) rebuild it.
        payload = self.__dict__.pop("_rs_font_payload", None)
        if payload is None or len(payload) != len(self.ttflist):
            payload = [
                (f.fname, f.index, f.name, f.style, f.variant,
                 f.weight if isinstance(f.weight, int)
                 else weight_dict.get(f.weight, 400),
                 str(f.stretch), str(f.size))
                for f in self.ttflist]
        _mplrs.set_font_list(payload)

    def addfont(self, path):
        """
        Cache the properties of the font at *path* to make it available to the
        `FontManager`.  The type of font is inferred from the path suffix.

        Parameters
        ----------
        path : str or path-like

        Notes
        -----
        This method is useful for adding a custom font without installing it in
        your operating system. See the `FontManager` singleton instance for
        usage and caveats about this function.
        """
        # Convert to string in case of a path as
        # afmFontProperty and FT2Font expect this
        path = os.fsdecode(path)
        if os.path.splitext(path)[1].lower() == ".afm":
            return
        for e in _mplrs.font_entries(path):
            self.ttflist.append(FontEntry(*e))
        if not getattr(self, "_defer_sync_rust", False):
            self._sync_rust()
        self._findfont_cached.cache_clear()

    @property
    def defaultFont(self):
        # Lazily evaluated (findfont then caches the result) to avoid including
        # the venv path in the json serialization.
        return {ext: self.findfont(family, fontext=ext)
                for ext, family in self.defaultFamily.items()}

    def get_default_weight(self):
        """
        Return the default font weight.
        """
        return self.__default_weight

    @staticmethod
    def get_default_size():
        """
        Return the default font size.
        """
        return mpl.rcParams['font.size']

    def set_default_weight(self, weight):
        """
        Set the default font weight.  The initial value is 'normal'.
        """
        self.__default_weight = weight

    @staticmethod
    def _expand_aliases(family):
        if family in ('sans', 'sans serif'):
            family = 'sans-serif'
        return mpl.rcParams['font.' + family]

    # Each of the scoring functions below should return a value between
    # 0.0 (perfect match) and 1.0 (terrible match)
    def score_family(self, families, family2):
        """
        Return a match score between the list of font families in
        *families* and the font family name *family2*.

        An exact match at the head of the list returns 0.0.

        A match further down the list will return between 0 and 1.

        No match will return 1.0.
        """
        if not isinstance(families, (list, tuple)):
            families = [families]
        elif len(families) == 0:
            return 1.0
        family2 = family2.lower()
        step = 1 / len(families)
        for i, family1 in enumerate(families):
            family1 = family1.lower()
            if family1 in font_family_aliases:
                options = [*map(str.lower, self._expand_aliases(family1))]
                if family2 in options:
                    idx = options.index(family2)
                    return (i + (idx / len(options))) * step
            elif family1 == family2:
                # The score should be weighted by where in the
                # list the font was found.
                return i * step
        return 1.0

    def score_style(self, style1, style2):
        """
        Return a match score between *style1* and *style2*.

        An exact match returns 0.0.

        A match between 'italic' and 'oblique' returns 0.1.

        No match returns 1.0.
        """
        if style1 == style2:
            return 0.0
        elif (style1 in ('italic', 'oblique')
              and style2 in ('italic', 'oblique')):
            return 0.1
        return 1.0

    def score_variant(self, variant1, variant2):
        """
        Return a match score between *variant1* and *variant2*.

        An exact match returns 0.0, otherwise 1.0.
        """
        if variant1 == variant2:
            return 0.0
        else:
            return 1.0

    def score_stretch(self, stretch1, stretch2):
        """
        Return a match score between *stretch1* and *stretch2*.

        The result is the absolute value of the difference between the
        CSS numeric values of *stretch1* and *stretch2*, normalized
        between 0.0 and 1.0.
        """
        try:
            stretchval1 = int(stretch1)
        except ValueError:
            stretchval1 = stretch_dict.get(stretch1, 500)
        try:
            stretchval2 = int(stretch2)
        except ValueError:
            stretchval2 = stretch_dict.get(stretch2, 500)
        return abs(stretchval1 - stretchval2) / 1000.0

    def score_weight(self, weight1, weight2):
        """
        Return a match score between *weight1* and *weight2*.

        The result is 0.0 if both weight1 and weight 2 are given as strings
        and have the same value.

        Otherwise, the result is the absolute value of the difference between
        the CSS numeric values of *weight1* and *weight2*, normalized between
        0.05 and 1.0.
        """
        # exact match of the weight names, e.g. weight1 == weight2 == "regular"
        if cbook._str_equal(weight1, weight2):
            return 0.0
        w1 = _normalize_weight(weight1)
        w2 = _normalize_weight(weight2)
        return 0.95 * (abs(w1 - w2) / 1000) + 0.05

    def score_size(self, size1, size2):
        """
        Return a match score between *size1* and *size2*.

        If *size2* (the size specified in the font file) is 'scalable', this
        function always returns 0.0, since any font size can be generated.

        Otherwise, the result is the absolute distance between *size1* and
        *size2*, normalized so that the usual range of font sizes (6pt -
        72pt) will lie between 0.0 and 1.0.
        """
        if size2 == 'scalable':
            return 0.0
        # Size value should have already been
        try:
            sizeval1 = float(size1)
        except ValueError:
            sizeval1 = self.default_size * font_scalings[size1]
        try:
            sizeval2 = float(size2)
        except ValueError:
            return 1.0
        return abs(sizeval1 - sizeval2) / 72

    def findfont(self, prop, fontext='ttf', directory=None,
                 fallback_to_default=True, rebuild_if_missing=True):
        """
        Find the path to the font file most closely matching the given font properties.

        Parameters
        ----------
        prop : str or `~matplotlib.font_manager.FontProperties`
            The font properties to search for. This can be either a
            `.FontProperties` object or a string defining a
            `fontconfig patterns`_.

        fontext : {'ttf', 'afm'}, default: 'ttf'
            The extension of the font file:

            - 'ttf': TrueType and OpenType fonts (.ttf, .ttc, .otf)
            - 'afm': Adobe Font Metrics (.afm)

        directory : str, optional
            If given, only search this directory and its subdirectories.
            If :envvar:`MPL_IGNORE_SYSTEM_FONTS` is set, then this defaults to
            Matplotlib's internal font directory.

        fallback_to_default : bool
            If True, will fall back to the default font family (usually
            "DejaVu Sans" or "Helvetica") if the first lookup hard-fails.

        rebuild_if_missing : bool
            Whether to rebuild the font cache and search again if the first
            match appears to point to a nonexisting font (i.e., the font cache
            contains outdated entries).

        Returns
        -------
        FontPath
            The filename of the best matching font.

        Notes
        -----
        This performs a nearest neighbor search.  Each font is given a
        similarity score to the target font properties.  The first font with
        the highest score is returned.  If no matches below a certain
        threshold are found, the default font (usually DejaVu Sans) is
        returned.

        The result is cached, so subsequent lookups don't have to
        perform the O(n) nearest neighbor search.

        See the `W3C Cascading Style Sheet, Level 1
        <http://www.w3.org/TR/1998/REC-CSS2-19980512/>`_ documentation
        for a description of the font finding algorithm.

        .. _fontconfig patterns:
           https://www.freedesktop.org/software/fontconfig/fontconfig-user.html
        """
        # Pass the relevant rcParams (and the font manager, as `self`) to
        # _findfont_cached so to prevent using a stale cache entry after an
        # rcParam was changed.
        rc_params = tuple([tuple(e) if isinstance(e, list) else e
                           for e in map(mpl.rcParams._get, _RS_FONT_RC_KEYS)
                           ])  # Make this hashable.
        if directory is None and os.getenv('MPL_IGNORE_SYSTEM_FONTS'):
            directory = os.path.join(mpl.get_data_path(), 'fonts')
        ret = self._findfont_cached(
            prop, fontext, directory, fallback_to_default, rebuild_if_missing,
            rc_params)
        if isinstance(ret, cbook._ExceptionInfo):
            raise ret.to_exception()
        return ret

    def get_font_names(self):
        """Return the list of available fonts."""
        return list({font.name for font in self.ttflist})

    def _find_fonts_by_props(self, prop, fontext='ttf', directory=None,
                             fallback_to_default=True, rebuild_if_missing=True):
        """
        Find the paths to the font files most closely matching the given properties.

        Parameters
        ----------
        prop : str or `~matplotlib.font_manager.FontProperties`
            The font properties to search for. This can be either a
            `.FontProperties` object or a string defining a
            `fontconfig patterns`_.

        fontext : {'ttf', 'afm'}, default: 'ttf'
            The extension of the font file:

            - 'ttf': TrueType and OpenType fonts (.ttf, .ttc, .otf)
            - 'afm': Adobe Font Metrics (.afm)

        directory : str, optional
            If given, only search this directory and its subdirectories.

        fallback_to_default : bool
            If True, will fall back to the default font family (usually
            "DejaVu Sans" or "Helvetica") if none of the families were found.

        rebuild_if_missing : bool
            Whether to rebuild the font cache and search again if the first
            match appears to point to a nonexisting font (i.e., the font cache
            contains outdated entries).

        Returns
        -------
        list[FontPath]
            The paths of the fonts found.

        Notes
        -----
        This is an extension/wrapper of the original findfont API, which only
        returns a single font for given font properties. Instead, this API
        returns a list of filepaths of multiple fonts which closely match the
        given font properties.  Since this internally uses the original API,
        there's no change to the logic of performing the nearest neighbor
        search.  See `findfont` for more details.
        """

        prop = FontProperties._from_any(prop)

        fpaths = []
        for family in prop.get_family():
            cprop = prop.copy()
            cprop.set_family(family)  # set current prop's family

            try:
                fpaths.append(
                    self.findfont(
                        cprop, fontext, directory,
                        fallback_to_default=False,  # don't fallback to default
                        rebuild_if_missing=rebuild_if_missing,
                    )
                )
            except ValueError:
                if family in font_family_aliases:
                    _log.warning(
                        "findfont: Generic family %r not found because "
                        "none of the following families were found: %s",
                        family, ", ".join(self._expand_aliases(family))
                    )
                else:
                    _log.warning("findfont: Font family %r not found.", family)

        # only add default family if no other font was found and
        # fallback_to_default is enabled
        if not fpaths:
            if fallback_to_default:
                dfamily = self.defaultFamily[fontext]
                cprop = prop.copy()
                cprop.set_family(dfamily)
                fpaths.append(
                    self.findfont(
                        cprop, fontext, directory,
                        fallback_to_default=True,
                        rebuild_if_missing=rebuild_if_missing,
                    )
                )
            else:
                raise ValueError("Failed to find any font, and fallback "
                                 "to the default font was disabled")

        return fpaths

    def _findfont_fast_terms(self, prop):
        """Precompute the prop-side terms of the findfont scoring loop.

        Returns ``(family_scores, style, variant, weight, weight_value,
        stretch_value, size_value)`` where *family_scores* maps a
        lowercased font family name to exactly the value
        ``score_family(prop.get_family(), name)`` would return (1.0 for
        names not in the dict).  Raises for prop values the scoring
        functions would reject, so the caller can fall back to the
        original loop and preserve its error behavior.
        """
        families = prop.get_family()
        if not isinstance(families, (list, tuple)):
            families = [families]
        family_scores = {}
        if families:
            step = 1 / len(families)
            for i, family1 in enumerate(families):
                family1 = family1.lower()
                if family1 in font_family_aliases:
                    options = [option.lower()
                               for option in self._expand_aliases(family1)]
                    for idx, option in enumerate(options):
                        # The first (earliest) match wins, as in
                        # score_family; setdefault keeps it.
                        family_scores.setdefault(
                            option, (i + (idx / len(options))) * step)
                else:
                    family_scores.setdefault(family1, i * step)
        weight1 = prop.get_weight()
        # _normalize_weight raises KeyError for an unknown weight name,
        # as score_weight would on the first font it scores.
        weight1_val = _normalize_weight(weight1)
        stretch1 = prop.get_stretch()
        try:
            stretch1_val = int(stretch1)
        except ValueError:
            stretch1_val = stretch_dict.get(stretch1, 500)
        size1 = prop.get_size()
        try:
            size1_val = float(size1)
        except ValueError:
            size1_val = self.default_size * font_scalings[size1]
        return (family_scores, prop.get_style(), prop.get_variant(),
                weight1, weight1_val, stretch1_val, size1_val)

    @lru_cache(1024)
    def _findfont_cached(self, prop, fontext, directory, fallback_to_default,
                         rebuild_if_missing, rc_params):

        prop = FontProperties._from_any(prop)

        fname = prop.get_file()
        if fname is not None:
            return fname

        if fontext == 'afm':
            fontlist = self.afmlist
        else:
            fontlist = self.ttflist

        best_score = 1e64
        best_font = None

        _log.debug('findfont: Matching %s.', prop)
        if directory is not None:
            from pathlib import Path
            directory = Path(directory)
        # Fast scan, exactly equivalent to the loop below: the family
        # score depends only on the (lowercased) font name, so it is
        # precomputed into a dict once instead of re-expanding generic
        # family aliases (an rcParams lookup plus a list scan) for every
        # font -- with thousands of system fonts that re-expansion
        # dominated findfont.  The remaining scores are inlined with the
        # prop-side values hoisted out of the loop, and a font whose
        # family term alone cannot beat the current best is skipped
        # (every other term is >= 0, so it could not replace the best
        # font either).  Anything unusual -- a directory filter, debug
        # logging (which logs every score), overridden scoring methods,
        # a FontProperties subclass, or prop values the precomputation
        # cannot handle -- falls back to the original loop.
        fast = None
        if (directory is None and type(prop) is FontProperties
                and type(self).score_family is FontManager.score_family
                and type(self).score_style is FontManager.score_style
                and type(self).score_variant is FontManager.score_variant
                and type(self).score_weight is FontManager.score_weight
                and type(self).score_stretch is FontManager.score_stretch
                and type(self).score_size is FontManager.score_size
                and type(self)._expand_aliases is FontManager._expand_aliases
                and not _log.isEnabledFor(10)):  # logging.DEBUG
            try:
                fast = self._findfont_fast_terms(prop)
            except Exception:
                fast = None
        if fast is not None:
            (family_scores, style1, variant1, weight1, weight1_val,
             stretch1_val, size1_val) = fast
            style1_io = style1 in ('italic', 'oblique')
            weight1_is_str = isinstance(weight1, str)
            get_family_score = family_scores.get
            # Font stretch/weight values repeat across the list; cache
            # their numeric forms for this scan.  (Unhashable values
            # raise TypeError here just as the dict lookups in
            # score_stretch/_normalize_weight would.)
            stretch_vals = {}
            weight_vals = {}
            for font in fontlist:
                # Matching family should have top priority, so multiply
                # it by 10.
                score = get_family_score(font.name.lower(), 1.0) * 10
                if score >= best_score:
                    continue
                style2 = font.style
                if style1 == style2:
                    pass
                elif style1_io and style2 in ('italic', 'oblique'):
                    score += 0.1
                else:
                    score += 1.0
                if variant1 != font.variant:
                    score += 1.0
                if score >= best_score:
                    continue
                weight2 = font.weight
                if not (weight1_is_str and weight1 == weight2):
                    weight2_val = weight_vals.get(weight2)
                    if weight2_val is None:
                        weight2_val = _normalize_weight(weight2)
                        weight_vals[weight2] = weight2_val
                    score += (0.95 * (abs(weight1_val - weight2_val)
                                       / 1000) + 0.05)
                    if score >= best_score:
                        continue
                stretch2 = font.stretch
                stretch2_val = stretch_vals.get(stretch2)
                if stretch2_val is None:
                    try:
                        stretch2_val = int(stretch2)
                    except ValueError:
                        stretch2_val = stretch_dict.get(stretch2, 500)
                    stretch_vals[stretch2] = stretch2_val
                score += abs(stretch1_val - stretch2_val) / 1000.0
                size2 = font.size
                if size2 != 'scalable':
                    try:
                        score += abs(size1_val - float(size2)) / 72
                    except ValueError:
                        score += 1.0
                if score < best_score:
                    best_score = score
                    best_font = font
                if score == 0:
                    break
        else:
            for font in fontlist:
                if (directory is not None and
                        directory not in Path(font.fname).parents):
                    continue
                # Matching family should have top priority, so multiply
                # it by 10.
                score = (self.score_family(prop.get_family(), font.name) * 10
                         + self.score_style(prop.get_style(), font.style)
                         + self.score_variant(prop.get_variant(), font.variant)
                         + self.score_weight(prop.get_weight(), font.weight)
                         + self.score_stretch(prop.get_stretch(), font.stretch)
                         + self.score_size(prop.get_size(), font.size))
                _log.debug('findfont: score(%s) = %s', font, score)
                if score < best_score:
                    best_score = score
                    best_font = font
                if score == 0:
                    break
        if best_font is not None and (_normalize_weight(prop.get_weight()) !=
                                      _normalize_weight(best_font.weight)):
            _log.warning(
                'findfont: Failed to find font weight %s for %s, now using %s.',
                prop.get_weight(), best_font.name, best_font.weight)

        if best_font is None or best_score >= 10.0:
            if fallback_to_default:
                _log.warning(
                    'findfont: Font family %s not found. Falling back to %s.',
                    prop.get_family(), self.defaultFamily[fontext])
                for family in map(str.lower, prop.get_family()):
                    if family in font_family_aliases:
                        _log.warning(
                            "findfont: Generic family %r not found because "
                            "none of the following families were found: %s",
                            family, ", ".join(self._expand_aliases(family)))
                default_prop = prop.copy()
                default_prop.set_family(self.defaultFamily[fontext])
                return self.findfont(default_prop, fontext, directory,
                                     fallback_to_default=False)
            else:
                # This return instead of raise is intentional, as we wish to
                # cache that it was not found, which will not occur if it was
                # actually raised.
                return cbook._ExceptionInfo(
                    ValueError,
                    f"Failed to find font {prop}, and fallback to the default font was "
                    f"disabled"
                )
        else:
            _log.debug('findfont: Matching %s to %s (%r) with score of %f.',
                       prop, best_font.name, best_font.fname, best_score)
            result = best_font.fname

        if not os.path.isfile(result):
            if rebuild_if_missing:
                _log.info(
                    'findfont: Found a missing font file.  Rebuilding cache.')
                new_fm = _load_fontmanager(try_read_cache=False)
                # Replace self by the new fontmanager, because users may have
                # a reference to this specific instance.
                # TODO: _load_fontmanager should really be (used by) a method
                # modifying the instance in place.
                vars(self).update(vars(new_fm))
                return self.findfont(
                    prop, fontext, directory, rebuild_if_missing=False)
            else:
                # This return instead of raise is intentional, as we wish to
                # cache that it was not found, which will not occur if it was
                # actually raised.
                return cbook._ExceptionInfo(ValueError, "No valid font could be found")

        return FontPath(_cached_realpath(result), best_font.index)


@_api.deprecated("3.11")
def is_opentype_cff_font(filename):
    """
    Return whether the given font is a Postscript Compact Font Format Font
    embedded in an OpenType wrapper.  Used by the PostScript and PDF backends
    that cannot subset these fonts.
    """
    if os.path.splitext(filename)[1].lower() == '.otf':
        with open(filename, 'rb') as fd:
            return fd.read(4) == b"OTTO"
    else:
        return False


@lru_cache(64)
def _get_font(font_filepaths, *, _kerning_factor, thread_id,
              enable_last_resort):
    from . import ft2font
    (first_fontpath, first_fontindex), *rest = font_filepaths
    fallback_list = [
        ft2font.FT2Font(fpath, face_index=index,
                        _kerning_factor=_kerning_factor)
        for fpath, index in rest
    ]
    last_resort_path = _cached_realpath(
        os.path.join(mpl.get_data_path(), 'fonts', 'ttf',
                     'LastResortHE-Regular.ttf'))
    try:
        last_resort_index = font_filepaths.index((last_resort_path, 0))
    except ValueError:
        last_resort_index = -1
        # Add Last Resort font so we always have glyphs regardless of font, unless we're
        # already in the list.
        if enable_last_resort:
            fallback_list.append(
                ft2font.FT2Font(last_resort_path,
                                _kerning_factor=_kerning_factor,
                                _warn_if_used=True))
            last_resort_index = len(fallback_list)
    font = ft2font.FT2Font(
        first_fontpath, face_index=first_fontindex,
        _fallback_list=fallback_list,
        _kerning_factor=_kerning_factor
    )
    # Ensure we are using the right charmap for the Last Resort font; FreeType picks the
    # Unicode one by default, but this exists only for Windows, and is empty.
    if last_resort_index == 0:
        font.set_charmap(0)
    elif last_resort_index > 0:
        fallback_list[last_resort_index - 1].set_charmap(0)
    return font


# FT2Font objects cannot be used across fork()s because they reference the same
# FT_Library object.  While invalidating *all* existing FT2Fonts after a fork
# would be too complicated to be worth it, the main way FT2Fonts get reused is
# via the cache of _get_font, which we can empty upon forking (not on Windows,
# which has no fork() or register_at_fork()).
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_get_font.cache_clear)


@lru_cache(64)
def _cached_realpath(path):
    # Resolving the path avoids embedding the font twice in pdf/ps output if a
    # single font is selected using two different relative paths.
    return os.path.realpath(path)


@_api.delete_parameter('3.11', 'hinting_factor')
def get_font(font_filepaths, hinting_factor=None):
    """
    Get an `.ft2font.FT2Font` object given a list of file paths.

    Parameters
    ----------
    font_filepaths : Iterable[str, bytes, os.PathLike, FontPath], \
str, bytes, os.PathLike, FontPath
        Relative or absolute paths to the font files to be used.

        If a single string, bytes, or `os.PathLike`, then it will be treated
        as a list with that entry only.

        If more than one filepath is passed, then the returned FT2Font object
        will fall back through the fonts, in the order given, to find a needed
        glyph.

    Returns
    -------
    `.ft2font.FT2Font`

    """
    match font_filepaths:
        case FontPath(path, index):
            paths = ((_cached_realpath(path), index), )
        case str() | bytes() | os.PathLike() as path:
            paths = ((_cached_realpath(path), 0), )
        case _:
            paths = tuple(
                (_cached_realpath(fname.path), fname.face_index)
                if isinstance(fname, FontPath) else (_cached_realpath(fname), 0)
                for fname in font_filepaths)

    font = _get_font(
        # must be a tuple to be cached
        paths,
        _kerning_factor=mpl.rcParams['text.kerning_factor'],
        # also key on the thread ID to prevent segfaults with multi-threading
        thread_id=_thread.get_ident(),
        enable_last_resort=mpl.rcParams['font.enable_last_resort'],
    )
    # Ensure the transform is always consistent.
    font._set_transform([[0x10000, 0], [0, 0x10000]], [0, 0])
    return font


def _font_entries_from_json(entries, payload=None):
    # Fast path for the font cache formats: entries are either dicts
    # (written by json_dump, cache version mplrs-2 and earlier) or
    # positional arrays (the compact mplrs-3 cache, see
    # _write_font_cache).  FontEntry objects are built by filling
    # __dict__ directly instead of through the frozen dataclass
    # __init__ (eight object.__setattr__ calls per font); the result
    # is indistinguishable -- equality, hash, repr and pickle all use
    # the field values.  Relative fnames are bundled fonts, stored
    # relative to the data path.
    data_path = mpl.get_data_path()
    join = os.path.join
    result = []
    append = result.append
    new_entry = object.__new__
    if entries and type(entries[0]) is list and os.sep == '/':
        # Compact cache format on a POSIX path: fnames are absolute
        # unless they are bundled fonts stored relative to the data
        # path.  A malformed entry raises, and the caller rebuilds.
        for o in entries:
            if type(o) is not list:
                raise ValueError("mixed font cache entry formats")
            fname, index, name, style, variant, weight, stretch, size = o
            if not fname.startswith('/'):
                fname = join(data_path, fname)
            entry = new_entry(FontEntry)
            entry.__dict__.update(
                fname=fname, index=index, name=name, style=style,
                variant=variant, weight=weight, stretch=stretch, size=size)
            append(entry)
            if payload is not None:
                payload.append((
                    fname, index, name, style, variant,
                    weight if isinstance(weight, int)
                    else weight_dict.get(weight, 400),
                    str(stretch), str(size)))
        return result
    isabs = os.path.isabs
    for o in entries:
        if type(o) is list:
            fname, index, name, style, variant, weight, stretch, size = o
        else:
            fname = o["fname"]
            index = o["index"]
            name = o["name"]
            style = o["style"]
            variant = o["variant"]
            weight = o["weight"]
            stretch = o["stretch"]
            size = o["size"]
        if not isabs(fname):
            fname = join(data_path, fname)
        entry = new_entry(FontEntry)
        entry.__dict__.update(
            fname=fname, index=index, name=name, style=style,
            variant=variant, weight=weight, stretch=stretch, size=size)
        append(entry)
        if payload is not None:
            payload.append((
                fname, index, name, style, variant,
                weight if isinstance(weight, int)
                else weight_dict.get(weight, 400),
                str(stretch), str(size)))
    return result


class _JsonScannerContext:
    """The attributes CPython's _json C scanner reads from its context
    (the same values json.JSONDecoder sets for a plain loads())."""

    object_hook = None
    object_pairs_hook = None
    parse_float = float
    parse_int = int
    parse_constant = {"Infinity": float("inf"),
                      "-Infinity": float("-inf"),
                      "NaN": float("nan")}.__getitem__
    strict = True
    memo = {}


_json_scan_once = None


def _json_loads(text):
    """json.loads(text) without importing the json package.

    Importing json (and its decoder/encoder/scanner modules) costs
    milliseconds on every process start, but the font cache is the
    only JSON parsed while building a figure.  CPython's _json C
    scanner -- the same scanner json.loads uses -- imports in a
    fraction of that time and parses at the same speed; it only
    imports the json package itself if it has to raise
    JSONDecodeError.  Anything unexpected falls back to json.loads.
    """
    global _json_scan_once
    import sys
    if "json" in sys.modules:
        import json
        return json.loads(text)
    try:
        if _json_scan_once is None:
            import _json
            scan = _json.make_scanner(_JsonScannerContext())
            # Probe once: if the private scanner interface ever
            # changes, fall back to the json package for good.
            probe = '{"a": [1, 2.5, null]}'
            if scan(probe, 0) != ({"a": [1, 2.5, None]}, len(probe)):
                raise TypeError("unexpected _json scanner")
            _json_scan_once = scan
        data, end = _json_scan_once(text, 0)
    except (ImportError, TypeError, AttributeError):
        import json
        return json.loads(text)
    except StopIteration:
        # Truncated input: the C scanner signals it with StopIteration
        # where json.loads raises JSONDecodeError (a ValueError).
        raise ValueError("truncated JSON in font cache") from None
    if text[end:].strip():
        raise ValueError("extra data after JSON in font cache")
    return data


def _write_font_cache(fm, filename):
    """Write *fm* to the compact font cache at *filename*.

    Same information as json_dump, but the font lists are positional
    arrays without indentation: with thousands of system fonts the
    repeated dict keys of the json_dump format more than double the
    file size and the parse time on every process start.  Bundled
    font paths are stored relative to the data path, as json_dump
    does.  Raises OSError on failure; callers ignore it, as with a
    failed json_dump.
    """
    import json
    data_path = mpl.get_data_path()
    prefix = data_path + os.sep

    def entries(fontlist):
        result = []
        for f in fontlist:
            fname = f.fname
            if fname.startswith(prefix):
                fname = fname[len(prefix):]
            result.append([fname, f.index, f.name, f.style, f.variant,
                           f.weight, f.stretch, f.size])
        return result

    data = dict(fm.__dict__, __class__='FontManager',
                ttflist=entries(fm.ttflist), afmlist=entries(fm.afmlist))
    data.pop('_font_dirs', None)
    data.pop('_rs_font_payload', None)
    # The directories the cached fonts live in, so loading can tell
    # from their mtimes whether any font file may have been removed
    # since the cache was written (see _load_fontmanager).
    data['_font_dirs'] = sorted({
        os.path.dirname(f.fname) for f in fm.ttflist})
    with cbook._lock_path(filename), open(filename, 'w') as fh:
        json.dump(data, fh, separators=(',', ':'))


def _json_load_fontmanager(filename):
    """Load a FontManager from the JSON cache, faster than json_load.

    Falls back to raising on any unexpected structure; the caller then
    rebuilds the font manager from scratch, as with a corrupt cache.
    """
    with open(filename) as fh:
        data = _json_loads(fh.read())
    if data.pop("__class__", None) != "FontManager":
        raise ValueError("font cache does not contain a FontManager")
    fm = FontManager.__new__(FontManager)
    fm.__dict__.update(data)
    # Build the Rust font payload in the same pass over the entries;
    # _sync_rust consumes it instead of walking ttflist a second time.
    payload = []
    fm.ttflist = _font_entries_from_json(data["ttflist"], payload)
    fm.afmlist = _font_entries_from_json(data["afmlist"])
    fm._rs_font_payload = payload
    return fm


def _font_dirs_unchanged(fm, cache_path):
    """Whether no cached font directory changed since the cache write.

    Deleting (or adding) a file updates its directory's mtime, so if
    every directory recorded in the cache is older than the cache
    file itself, no cached font file has been removed and the
    per-file existence check can be skipped.  Anything else -- a
    directory touched since, missing, or not recorded (a cache
    written before this was recorded) -- falls back to that check.
    """
    dirs = fm.__dict__.get('_font_dirs')
    if not dirs:
        return False
    try:
        cache_mtime = os.stat(cache_path).st_mtime_ns
        return all(os.stat(directory).st_mtime_ns < cache_mtime
                   for directory in dirs)
    except OSError:
        return False


def _all_font_files_exist(ttflist):
    # Check that every cached font file still exists, listing each font
    # directory once instead of stat-ing every font file (a system font
    # directory can hold thousands of files).  This only checks that a
    # directory entry with the font's name exists, not that it is a
    # regular file: if a font path was replaced by something else,
    # findfont's isfile check on the chosen font still triggers a cache
    # rebuild, as it does for a deleted font.
    dirs = {}
    sep = os.sep
    for font in ttflist:
        fname = font.fname
        if os.altsep is None:
            # os.path.split without the function call overhead; this
            # loop runs once per cached font on every process start.
            directory, _, basename = fname.rpartition(sep)
            if not directory and fname.startswith(sep):
                directory = sep
        else:
            directory, basename = os.path.split(fname)
        files = dirs.get(directory)
        if files is None:
            try:
                files = set(os.listdir(directory))
            except OSError:
                files = set()
            dirs[directory] = files
        if basename not in files:
            return False
    return True


def _load_fontmanager(*, try_read_cache=True):
    fm_path = os.path.join(
        mpl.get_cachedir(), f"fontlist-{FontManager.__version__}.json")
    if try_read_cache:
        try:
            fm = _json_load_fontmanager(fm_path)
        except Exception:
            pass
        else:
            if (getattr(fm, "_version", object()) == FontManager.__version__
                    and (_font_dirs_unchanged(fm, fm_path)
                         or _all_font_files_exist(fm.ttflist))):
                _log.debug("Using fontManager instance from %s", fm_path)
                if not fm.__dict__.get('_font_dirs'):
                    # Cache written before the directories were
                    # recorded: rewrite it once so later processes
                    # can take the mtime shortcut above.
                    try:
                        _write_font_cache(fm, fm_path)
                    except Exception:
                        pass
                fm._sync_rust()
                return fm
        # Migrate a cache written by the previous format version
        # (mplrs-2, the json_dump dict format) instead of rescanning
        # every system font: parse it once, then write the compact
        # cache for subsequent processes.  The old file is left in
        # place, so downgrading still finds its cache.
        old_path = os.path.join(mpl.get_cachedir(), "fontlist-mplrs-2.json")
        try:
            fm = _json_load_fontmanager(old_path)
        except Exception:
            pass
        else:
            if (getattr(fm, "_version", object()) == "mplrs-2"
                    and _all_font_files_exist(fm.ttflist)):
                _log.debug("Migrating fontManager cache from %s", old_path)
                fm._version = FontManager.__version__
                try:
                    _write_font_cache(fm, fm_path)
                except Exception:
                    pass
                fm._sync_rust()
                return fm
    fm = FontManager()
    try:
        _write_font_cache(fm, fm_path)
    except Exception:
        pass
    _log.info("generated new fontManager")
    return fm


class _LazyFontManager:
    """Placeholder for the ``fontManager`` singleton until first use.

    Building the real FontManager parses the font cache (over a megabyte
    of JSON on systems with many fonts), which used to happen at import
    time even for processes that never draw text.  This placeholder
    defers that work until an attribute is read or written, then turns
    itself into the real FontManager in place (by swapping __class__ and
    __dict__), so every existing reference -- including modules that did
    ``from .font_manager import fontManager`` -- sees the loaded instance
    with its identity preserved.

    Note that ``isinstance(fontManager, FontManager)`` is False until the
    first attribute access loads it.
    """

    _load_lock = _thread.allocate_lock()

    def _load(self):
        with _LazyFontManager._load_lock:
            if type(self) is _LazyFontManager:
                fm = _load_fontmanager()
                # Bypass __setattr__ below, which would recurse into _load
                # and deadlock on the lock.
                object.__setattr__(self, "__class__", FontManager)
                self.__dict__.update(fm.__dict__)
        return self

    def __getattr__(self, name):
        return getattr(self._load(), name)

    def __setattr__(self, name, value):
        setattr(self._load(), name, value)

    def __delattr__(self, name):
        delattr(self._load(), name)

    def __repr__(self):
        if type(self) is _LazyFontManager:
            return "<fontManager (not yet loaded)>"
        return super().__repr__()


fontManager = _LazyFontManager()


def _ensure_font_manager_loaded():
    """Load the real ``fontManager`` (and sync its font list to Rust).

    The Rust core resolves font families against the list synced by
    ``FontManager._sync_rust`` when the singleton materializes.  Code
    paths that hand text straight to Rust without touching a
    ``fontManager`` attribute first -- a figure-level ``Text`` drawn by
    the native figure, say, in a process that never created an Axes --
    must call this first, or the text silently draws with an empty
    font list.  A no-op (one type check) once loaded.
    """
    if type(fontManager) is _LazyFontManager:
        fontManager._load()


@functools.wraps(FontManager.findfont)
def findfont(*args, **kwargs):
    return fontManager.findfont(*args, **kwargs)


@functools.wraps(FontManager.get_font_names)
def get_font_names(*args, **kwargs):
    return fontManager.get_font_names(*args, **kwargs)
