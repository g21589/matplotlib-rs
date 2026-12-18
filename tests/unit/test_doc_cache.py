"""The precomputed Artist docs (_doc_cache.py) must equal live computation, and
cover every Artist class of matplotlib_rs (see tools/gen_doc_cache.py)."""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
code = r'''
import os
import sys
sys.path.insert(0, "python")
import matplotlib_rs
matplotlib_rs.install()
import matplotlib.pyplot
# pyplot imports its modules (figure, the projections, ...) when first used
matplotlib.pyplot.figure
import matplotlib.projections.geo, matplotlib.projections.polar  # (imported on first use)
import mpl_toolkits.mplot3d, mpl_toolkits.axes_grid1, mpl_toolkits.axisartist
import matplotlib.tri, matplotlib.animation, matplotlib.widgets, matplotlib.sankey
import matplotlib.artist as martist
from matplotlib_rs import _doc_cache
bad = []
for (mod, qual), (doc, setters) in _doc_cache.DOCS.items():
    cls = sys.modules.get(mod)
    for part in qual.split("."):
        cls = getattr(cls, part, None)
    if cls is None:
        bad.append((mod, qual, "missing"))
        continue
    if martist.ArtistInspector(cls).get_setters() != setters:
        bad.append((mod, qual, "setters"))
    os.environ["MPLRS_NO_DOC_CACHE"] = "1"
    if martist.kwdoc(cls) != doc:
        bad.append((mod, qual, "kwdoc"))
    del os.environ["MPLRS_NO_DOC_CACHE"]
# The classes the generator caches: those defined in a module body.
seen, stack = set(), [martist.Artist]
while stack:
    cls = stack.pop()
    if cls not in seen:
        seen.add(cls)
        stack.extend(cls.__subclasses__())
for cls in seen:
    obj = sys.modules.get(cls.__module__)
    for part in cls.__qualname__.split("."):
        obj = getattr(obj, part, None)
    key = (cls.__module__, cls.__qualname__)
    if obj is cls and cls.__module__.startswith("matplotlib_rs") and key not in _doc_cache.DOCS:
        bad.append((*key, "not cached"))
print(len(_doc_cache.DOCS), "classes;", "stale:", bad)
sys.exit(1 if bad else 0)
'''
r = subprocess.run([sys.executable, "-c", code], cwd=os.path.join(here, "..", ".."))
sys.exit(r.returncode)
