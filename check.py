"""Self check of an installed hermes-memory, with no network or model call.

Run it on the interpreter Hermes runs on, inside the install to check:

    python check.py [--source HERMES_SOURCE_DIR]

It registers every module of the plugin on a recorder and compares what they asked for
with what this Hermes offers: each hook must be in VALID_HOOKS and each middleware in
VALID_MIDDLEWARE. Exit 0 when all are known and every module registered something.
"""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


class Recorder:
    """Stands in for Hermes's plugin context and keeps what a module registers."""

    def __init__(self):
        self.hooks, self.middleware, self.other = [], [], []

    def register_hook(self, name, callback, *args, **kwargs):
        self.hooks.append(name)

    def register_middleware(self, kind, callback, *args, **kwargs):
        self.middleware.append(kind)

    def __getattr__(self, name):
        if not name.startswith('register_'):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.other.append(name)


def registered():
    """Return {module: Recorder} for the modules the plugin registers."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        'hermes_memory', HERE / '__init__.py', submodule_search_locations=[str(HERE)])
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    spec.loader.exec_module(plugin)
    seen = {}
    for name in plugin.MODULES:
        seen[name] = Recorder()
        importlib.import_module(f'{spec.name}.{name}').register(seen[name])
    return seen


def main(argv):
    if argv[:1] == ['--source'] and len(argv) == 2:
        sys.path.insert(0, argv[1])
    elif argv:
        print('usage: check.py [--source HERMES_SOURCE_DIR]', file=sys.stderr)
        return 2
    from hermes_cli.middleware import VALID_MIDDLEWARE
    from hermes_cli.plugins import VALID_HOOKS
    good = True
    for name, seen in registered().items():
        unknown = sorted({hook for hook in seen.hooks if hook not in VALID_HOOKS}
                         | {kind for kind in seen.middleware if kind not in VALID_MIDDLEWARE})
        ok = not unknown and bool(seen.hooks or seen.middleware or seen.other)
        good = good and ok
        asked = ', '.join(seen.hooks + seen.middleware + seen.other) or 'nothing'
        print(f'{name}: {"ok" if ok else "FAILED"} ({asked}{"; unknown to this Hermes: " + ", ".join(unknown) if unknown else ""})')
    return 0 if good else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
