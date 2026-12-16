#!/usr/bin/env python3
"""Where two parts of the engine said different things of one matter, in recorded runs.

    tools/inconsistencies.py [run.jsonl ...]      # default: the latest run
    tools/inconsistencies.py --all                # every recorded run
    tools/inconsistencies.py --count ...          # the counts alone

The engine records each as an 'inconsistency' event (sim/trace.py) and plays on. For a run made
before that (2026-12-16) what its trace and prompt log still show is worked out here: the actor's
mark against the world's ruling on who goes, exits held, and what the world check struck from a set-up.
The number after a call is its line in <run>.prompts.jsonl, from 0: what it was told is there.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

TRACES = Path.home() / '.local' / 'share' / 'alltheworldaplay' / 'logs' / 'traces'


def rows(path):
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row
            except ValueError:
                pass


def older(path):
    """The inconsistencies of a run that recorded none of its own."""
    prompts = path.with_suffix('.prompts.jsonl')
    marks = {}
    for i, p in enumerate(rows(prompts) if prompts.exists() else ()):
        reply = p.get('response') or ''
        if p.get('tag') in ('generate_dialog_turn', 'Character.generate_acts'):
            m = re.search(r'(?:<leaves>|#leaves[ \t]+)([^<\n]*)', reply)
            marks[p['owner']] = (p.get('tag'), i, (m.group(1).strip() if m else '') or 'no')
        elif p.get('tag') in ('stage.resolve_say', 'stage.resolve_deed'):
            asked = p['prompt'][-1]['content']
            who = re.search(r'\n(\S+) is about to:\n', asked)
            tag, at, mark = marks.pop(who.group(1), (None,) * 3) if who else (None,) * 3
            goes = re.search(r'"goes"\s*:\s*"([^"]*)"', reply)
            if tag and mark.lower().startswith('no') == bool(goes):
                deed = re.search(r'<deed>\n(.*?)\n</deed>', asked, re.S)
                yield {'act': p['act'], 'scene': p['scene'], 'about': 'going out of the scene (some are a step within it)', 'character': who.group(1),
                       'says': {"the actor's mark": mark, "the world's ruling": f'goes: {goes.group(1)}' if goes else 'stays'},
                       'deed': deed.group(1) if deed else '', 'calls': {tag: at, p.get('tag'): i}}
    for e in rows(path):
        if e.get('kind') == 'exit_held':
            yield {**e, 'about': 'going out of the scene', 'says': {'the act': 'goes', 'the rule that holds an exit': f"stays: {e.get('why')}"}}
        elif e.get('kind') == 'scene_check' and e.get('note'):
            yield {**e, 'about': "a scene's set-up", 'says': {'the stage manager and the world check': e['note']}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='*', type=Path)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--count', action='store_true')
    args = ap.parse_args()
    every = sorted((p for p in TRACES.glob('*.jsonl') if not p.name.endswith('.prompts.jsonl')), key=lambda p: p.stat().st_mtime)
    total = Counter()
    for path in args.runs or (every if args.all else every[-1:]):
        found = [e for e in rows(path) if e.get('kind') == 'inconsistency'] or list(older(path))
        counts = Counter(e['about'] for e in found)
        total += counts
        print(f"\n{path.stem}: " + (', '.join(f'{n} {k}' for k, n in counts.most_common()) or 'none'))
        for e in [] if args.count else found:
            print(f"  act {e.get('act')} scene {e.get('scene')} {e.get('character') or e.get('title') or ''}: {e['about']}")
            for who, what in e['says'].items():
                print(f"      {who}: {what}")
            for k in ('deed', 'used'):
                if e.get(k):
                    print(f"      ({k}: {e[k]})")
            if e.get('calls'):
                print('      calls: ' + ', '.join(f'{t} {i}' for t, i in e['calls'].items()))
    print('\nIn all: ' + (', '.join(f'{n} {k}' for k, n in total.most_common()) or 'none'))


if __name__ == '__main__':
    main()
