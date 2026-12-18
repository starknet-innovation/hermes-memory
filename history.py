"""Gives an assistant's memory the conversations and files Hermes already holds for it.

    hermes-python history.py PROFILE_HOME [--notes FOLDER] [--workers N] [--again]

Every message of every conversation in the profile's ``state.db`` that a person or the assistant wrote,
with its own date, as Hermes itself would show it: no summaries, no rewound or merely observed messages, no
scheduled jobs. Every file Hermes kept for the assistant, with the date it came. With --notes, also the
lines of the dated notes (``YYYY-MM-DD.md``) in that folder. A piece the store already has from the same
author is skipped, so it can run again. Run it with the gateway stopped; with --again every piece gets a
new vector from the model now configured. The vectors wait when the embeddings service is away: the
assistant's next turn asks for them again.
"""
import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import sqlite3
import sys
import time


def memory():
    spec = importlib.util.spec_from_file_location('concierge_memory', Path(__file__).with_name('memory.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('home')
    parser.add_argument('--notes')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--again', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, '/opt/hermes')
    r, home = memory(), Path(args.home)
    settings = r.settings_of(home)
    key = ''
    if settings['key_env']:
        for line in (home / '.env').read_text().splitlines():
            if line.startswith(settings['key_env'] + '='):
                key = line.split('=', 1)[1].strip().strip('"\'')
    store = r.Store(home / 'memory' / 'pieces.db', settings, key)
    from agent.redact import redact_for_egress
    with store.open() as c:
        have = {(row[0], row[1]) for row in c.execute('SELECT author, text FROM pieces')}
    rows = []

    def take(at, author, session, content):
        for p in r.pieces(redact_for_egress(content)):
            if (author, p) not in have:
                have.add((author, p))
                rows.append((at, author, session, p, None))
    with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as c:
        for role, content, at, session in c.execute(
                "SELECT m.role, m.content, m.timestamp, m.session_id FROM messages m JOIN sessions s ON s.id = m.session_id "
                "WHERE m.role IN ('user', 'assistant') AND m.content IS NOT NULL AND (m.active = 1 OR m.compacted = 1) "
                "AND m._compressed_summary = 0 AND COALESCE(m.observed, 0) = 0 AND m.display_kind IS NULL "
                "AND COALESCE(s.source, '') != 'cron' ORDER BY m.id"):
            if '[CONTEXT COMPACTION' in content or '[CONTEXT SUMMARY]' in content or content.startswith('\x00json:'):
                continue
            take(at, role, session, content)
    if args.notes:
        for path in sorted(Path(args.notes).glob('*.md')):
            try:
                at = datetime.fromisoformat(path.stem).replace(hour=12, tzinfo=timezone.utc).timestamp()
            except ValueError:
                at = path.stat().st_mtime
            take(at, 'note', path.name, path.read_text())
    for path in r.received(home, store.files()):
        rows.append((path.stat().st_mtime, 'user', '', f'Sent the assistant the file {path.name}', r.seen_by_assistant(home, path)))
    store.add(rows)
    print(f'{len(rows)} new pieces', flush=True)
    # Vectors in parallel: every worker takes its own share of the pieces still without one.
    start = time.time()
    with store.open() as c:
        if args.again:
            c.execute('UPDATE pieces SET vector = NULL, model = NULL')
        todo = c.execute('SELECT id, text FROM pieces WHERE vector IS NULL AND model IS NULL ORDER BY id').fetchall()
    shares = [todo[k:k + 64] for k in range(0, len(todo), 64)]

    def one(share):
        for attempt in range(4):
            try:
                found = store.vectors([text for _, text in share], 120)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        with store.lock:
            store.keep(share, found)
        return len(share)
    try:
        with cf.ThreadPoolExecutor(args.workers) as pool:
            done = sum(pool.map(one, shares))
    except Exception as error:
        print(f'the vectors wait for the embeddings service ({error})', flush=True)
        return 0
    print(f'{done} vectors in {time.time() - start:.0f} s, {sum(len(t) for _, t in todo)} characters', flush=True)


if __name__ == '__main__':
    sys.exit(main())
