"""The memory offline: what a turn leaves in the store, what comes back and in which order, the files it
names, and two assistants kept apart. Invented names only; no Hermes, no VM, no model and no service:
Hermes's provider base and the embeddings service are stood in for here."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
WORDS = ('boiler', 'budget', 'flight', 'bakery', 'plumber', 'lentils')


def vectors(self, texts, seconds):
    """One axis per known word: a text is close to another when they share one."""
    found = np.asarray([[1.0 * (word in text.lower()) for word in WORDS] + [0.01] for text in texts], dtype=np.float32)
    return found / np.linalg.norm(found, axis=1, keepdims=True)


class Memory(unittest.TestCase):
    def setUp(self):
        base = types.ModuleType('agent.memory_provider')
        base.MemoryProvider = object
        base.spawn_context_thread = lambda target, name=None: threading.Thread(target=target, name=name, daemon=True)
        patch = mock.patch.dict(sys.modules, {'agent': types.ModuleType('agent'), 'agent.memory_provider': base})
        patch.start()
        self.addCleanup(patch.stop)
        spec = importlib.util.spec_from_file_location('plugin_memory', ROOT / 'memory.py')
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'profiles'
        served = mock.patch.object(self.m.Store, 'vectors', vectors)
        served.start()
        self.addCleanup(served.stop)

    def assistant(self, name):
        home = self.root / name
        home.mkdir(parents=True)
        memory = self.m.Memory()
        memory.initialize('s', hermes_home=str(home))
        self.addCleanup(memory.shutdown)
        return memory, home

    def settle(self, memory):
        memory.todo.join()

    def test_a_turn_comes_back_dated_with_who_said_it(self):
        memory, _ = self.assistant('ana')
        memory.sync_turn('The boiler serial is KX-7741.', 'Noted.', session_id='s', turn_author={'name': 'Ana'})
        self.settle(memory)
        back = memory.prefetch('What was the boiler serial?')
        self.assertRegex(back, r'\[\d{4}-\d\d-\d\d, Ana\] The boiler serial is KX-7741\.')
        self.assertTrue(back.startswith(self.m.HEAD))

    def test_the_recent_one_is_ahead_among_equals_and_the_old_one_is_never_lost(self):
        memory, _ = self.assistant('ana')
        now = 1_800_000_000
        memory.store.add([(now - 400 * DAY, 'user', 's', 'The budget is 48000.', None), (now - DAY, 'user', 's', 'The budget is 52300.', None),
                          (now - 900 * DAY, 'user', 's', 'The flight is TP1357.', None)])
        memory.store.embed()
        self.assertEqual([row[2] for row in memory.store.closest('budget?', 1, now)], ['The budget is 52300.'])
        # Handed over oldest first, so that the later one reads as the current state.
        self.assertEqual([row[2] for row in memory.store.closest('budget?', 2, now)], ['The budget is 48000.', 'The budget is 52300.'])
        self.assertEqual([row[2] for row in memory.store.closest('flight?', 1, now)], ['The flight is TP1357.'])
        self.assertGreaterEqual(self.m.weight(0, now), self.m.OLD)

    def test_two_assistants_share_nothing(self):
        ana, ana_home = self.assistant('ana')
        ben, ben_home = self.assistant('ben')
        ana.sync_turn('The plumber comes on Tuesday.', 'Fine.', session_id='s')
        self.settle(ana)
        self.assertEqual(ben.prefetch('When does the plumber come?'), '')
        theirs = ana_home / 'cache/documents/native-inputs' / ('a' * 64) / 'scan.pdf'
        theirs.parent.mkdir(parents=True)
        theirs.write_text('x')
        self.assertIsNone(self.m.on_this_computer(ben_home, str(theirs)))
        self.assertIsNone(self.m.on_this_computer(ben_home, '/workspace/../../../ana/memory/pieces.db'))
        self.assertEqual(self.m.received(ben_home, set()), [])

    def test_a_received_file_is_named_once_where_hermes_keeps_it(self):
        memory, home = self.assistant('ana')
        file = home / 'cache/documents/native-inputs' / ('b' * 64) / 'report.pdf'
        file.parent.mkdir(parents=True)
        file.write_text('pdf')
        turn = [{'role': 'user', 'content': 'Here is the renovation report'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '1', 'function': {'name': 'read_file'}}, {'id': '2', 'function': {'name': 'terminal'}}]},
                {'role': 'tool', 'tool_call_id': '1', 'content': 'The boiler serial is KX-7741.'},
                {'role': 'tool', 'tool_call_id': '2', 'content': 'bakery listing of a folder'},
                {'role': 'assistant', 'content': 'Got it.'}]
        memory.sync_turn('Here is the renovation report', 'Got it.', session_id='s', messages=turn)
        memory.sync_turn('Thanks', 'Welcome.', session_id='s', messages=turn + [{'role': 'user', 'content': 'Thanks'}, {'role': 'assistant', 'content': 'Welcome.'}])
        self.settle(memory)
        place = f'/root/.hermes/cache/documents/native-inputs/{"b" * 64}/report.pdf'
        with memory.store.open() as c:
            named = c.execute('SELECT author, text FROM pieces WHERE file = ? ORDER BY id', (place,)).fetchall()
            everything = ' '.join(text for text, in c.execute('SELECT text FROM pieces'))
        self.assertEqual([author for author, _ in named], ['user', 'read'])
        self.assertIn('report.pdf', named[0][1])
        self.assertNotIn('listing of a folder', everything)
        self.assertIn(f'(file: {place})', memory.prefetch('the boiler?'))

    def test_what_hermes_writes_beside_a_received_clip_is_not_a_file_the_person_sent(self):
        memory, home = self.assistant('ana')
        folder = home / 'cache/documents/native-inputs' / ('d' * 64)
        folder.mkdir(parents=True)
        for name in ('walk.mov', '.sent.mp4', '.tmp_k3x9.tmp'):      # the clip, Hermes's own encode of it, and that one half written
            (folder / name).write_text(name)
        turn = [{'role': 'user', 'content': 'Look at this clip'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '1', 'function': {'name': 'video_analyze'}}]},
                {'role': 'tool', 'tool_call_id': '1', 'content': 'A plumber carries a boiler.'},
                {'role': 'assistant', 'content': 'Seen.'}]
        memory.sync_turn('Look at this clip', 'Seen.', session_id='s', messages=turn)
        place = f'/root/.hermes/cache/documents/native-inputs/{"d" * 64}/walk.mov'
        with memory.store.open() as c:
            self.assertEqual(c.execute('SELECT author, file FROM pieces WHERE file IS NOT NULL OR author = ? ORDER BY id', ('read',)).fetchall(),
                             [('user', place), ('read', place)])

    def test_a_sent_file_is_noted_however_its_tag_is_written(self):
        memory, home = self.assistant('ana')
        (home / 'cache/generated/images').mkdir(parents=True)
        for name in ('kite.png', 'boat.png'):
            (home / 'cache/generated/images' / name).write_text('png')
        memory.sync_turn('Send me the pictures', 'Here.', session_id='s', messages=[
            {'role': 'user', 'content': 'Send me the pictures'},
            {'role': 'assistant', 'content': 'Here.\nmedia:/root/.hermes/cache/generated/images/kite.png\nMedia: "/root/.hermes/cache/generated/images/boat.png"'}])
        self.assertEqual(memory.store.files(), {f'/root/.hermes/cache/generated/images/{name}' for name in ('kite.png', 'boat.png')})

    def test_a_file_from_before_the_memory_keeps_its_own_date(self):
        import os
        memory, home = self.assistant('ana')
        file = home / 'cache/documents/native-inputs' / ('c' * 64) / 'old.jpg'
        file.parent.mkdir(parents=True)
        file.write_text('jpg')
        os.utime(file, (1_700_000_000, 1_700_000_000))
        memory.sync_turn('What is the budget?', 'I do not know.', session_id='s')
        with memory.store.open() as c:
            self.assertEqual(c.execute('SELECT at, text FROM pieces WHERE file IS NOT NULL').fetchall(), [(1_700_000_000.0, 'Sent the assistant the file old.jpg')])

    def test_a_sent_file_keeps_every_version(self):
        memory, home = self.assistant('ana')
        work = home / 'sandboxes/docker/profile_ana-1/workspace'
        work.mkdir(parents=True)
        (home / 'cache/generated/images').mkdir(parents=True)
        (home / 'cache/generated/images/kite.png').write_text('png')
        places = []
        for version in ('flight TP1357', 'flight TP1361'):
            (work / 'plan.pdf').write_text(version)
            memory.sync_turn('Send me the plan', 'Here.', session_id='s', messages=[
                {'role': 'user', 'content': 'Send me the plan'},
                {'role': 'assistant', 'content': 'Here.\nMEDIA:/workspace/plan.pdf\nMEDIA:/root/.hermes/cache/generated/images/kite.png\nMEDIA:/etc/passwd'}])
            places.append(home / 'cache/documents/sent' / hashlib.sha256(version.encode()).hexdigest() / 'plan.pdf')
        self.assertEqual([p.read_text() for p in places], ['flight TP1357', 'flight TP1361'])
        files = memory.store.files()
        self.assertEqual(files, {f'/root/.hermes/{p.relative_to(home)}' for p in places} | {'/root/.hermes/cache/generated/images/kite.png'})

    def test_without_the_service_the_assistant_answers_and_loses_nothing(self):
        memory, _ = self.assistant('ana')

        def away(self, texts, seconds):
            raise OSError('connection refused')
        with mock.patch.object(self.m.Store, 'vectors', away), self.assertLogs(self.m.logger, 'WARNING'):
            memory.sync_turn('The bakery closes on Thursday.', 'Noted.', session_id='s')
            self.settle(memory)
            memory.store.add([(1, 'user', 's', 'bakery', None)])
            with memory.store.open() as c:
                c.execute("UPDATE pieces SET vector = ?, model = 'bge-m3' WHERE text = 'bakery'", (np.ones(7, dtype=np.float16).tobytes(),))
            self.assertEqual(memory.prefetch('the bakery?'), '')
        self.assertEqual(memory.prefetch('the bakery?'), '')          # and rests before it asks again
        memory.rest_until = 0
        memory.store.embed()
        self.assertIn('The bakery closes on Thursday.', memory.prefetch('the bakery?'))

    def test_settings_stay_on_this_machine_or_on_https(self):
        _, home = self.assistant('ana')
        (home / 'memory.json').write_text('{"base_url": "http://example.org/v1"}')
        with self.assertRaises(ValueError):
            self.m.settings_of(home)
        self.assertEqual(self.m.settings_of(self.root)['base_url'], 'http://127.0.0.1:8080/v1')


if __name__ == '__main__':
    unittest.main()
