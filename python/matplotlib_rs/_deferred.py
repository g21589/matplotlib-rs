"""Load a public module's implementation on demand."""
from _thread import RLock
import sys


class DeferredModule:
    def __init__(self, implementation, namespace):
        self.implementation = implementation
        self.namespace = namespace
        self.lock = RLock()
        self.started = False

    def load(self):
        with self.lock:
            if self.started:
                return
            from importlib.util import find_spec
            self.started = True
            before = self.namespace.copy()
            try:
                # Backend switching, monkeypatches and pickling rely on
                # functions and classes living in the public module. Get the
                # code via the package loader to retain bytecode caching.
                spec = find_spec(self.implementation)
                code = spec.loader.get_code(self.implementation)
                exec(code, self.namespace)
            except BaseException:
                # Allow retry after a failed import. Keep successfully
                # imported child modules, just as Python's import does.
                self.started = False
                for key in self.namespace.keys() - before.keys():
                    child = sys.modules.get(f"{before['__name__']}.{key}")
                    if child is None or child is not self.namespace[key]:
                        del self.namespace[key]
                self.namespace.update(before)
                raise
