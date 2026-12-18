"""hermes-memory: a memory for a Hermes agent. What was said, shown and sent comes back when it bears on the current message, with the place of the original file.

``memory`` registers a MemoryProvider (register_memory_provider), which an agent selects by this plugin's
name (``memory.provider``). Nothing here changes Hermes's code.
"""
import importlib

MODULES = ('memory',)


def register(ctx):
    for name in MODULES:
        importlib.import_module(f'.{name}', __name__).register(ctx)
