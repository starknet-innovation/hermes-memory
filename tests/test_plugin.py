"""The plugin as Hermes loads it: its module registers, and check.py finds what it asks for."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('plugin_check', ROOT / 'check.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class Plugin(unittest.TestCase):
    def setUp(self):
        constants = types.ModuleType('hermes_constants')
        constants.get_hermes_home = constants.get_default_hermes_root = lambda: Path(tempfile.gettempdir())
        context = types.ModuleType('gateway.session_context')
        context.get_session_env = lambda name, default='': ''
        base = types.ModuleType('agent.memory_provider')
        base.MemoryProvider, base.spawn_context_thread = object, None
        patch = mock.patch.dict(sys.modules, {'hermes_constants': constants, 'gateway': types.ModuleType('gateway'), 'gateway.session_context': context,
                                              'agent': types.ModuleType('agent'), 'agent.memory_provider': base})
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_module_registers_through_the_plugin(self):
        seen = check.registered()
        self.assertEqual({name: (r.hooks, r.middleware) for name, r in seen.items()}, {'memory': ([], [])})
        self.assertEqual(seen['memory'].other, ['register_memory_provider'])


if __name__ == '__main__':
    unittest.main()
