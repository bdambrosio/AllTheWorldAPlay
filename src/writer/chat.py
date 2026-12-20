"""Talking with a person of a play from outside it, while it is performed.

answer(run, name, k, i, asked) puts one thing to one person and returns what they say. The person
is given only what they could know (as for an account, accounts.py), with the play cut off where
the performance stands: scene number k (counted through the play from 0) with its first i items
played. The talk is kept in RUN/chat/<Name>.jsonl, one line for each thing asked, and its calls are
counted in RUN/chat_usage.json. Nothing here writes to the play, and the writer reads none of it.
"""
import json, sys, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accounts import present
from read_play import page_text, read
from write_play import MODEL, Model, fill, prompts

one_at_a_time = threading.Lock()   # the talk file and the count of calls are each written by one answer at a time


def talk(run, name):
    file = Path(run) / 'chat' / f'{name}.jsonl'
    return [json.loads(l) for l in file.read_text().splitlines() if l.strip()] if file.exists() else []


def materials(play, name, k, i, asked, so_far):
    order = [(a, s) for a in play['acts'] for s in a['scenes']]
    played = [(n, a, s) for n, (a, s) in enumerate(order) if n < k or (n == k and i > 0)]
    mine = [(n, a, s) for n, a, s in played if present(name, s)]
    says = next(p['says'] for p in play['people'] if p['name'] == name)
    facts = [f.get('fact', '') for f in play['book'].get('facts', []) if name in (f.get('known_to') or [])]
    wants = [f"Act {a['number']}, scene {s['number']}: {s['plan']['characters'][name].get('goal', '')}"
             for n, a, s in mine if name in (s['plan'].get('characters') or {})]
    text = '\n\n'.join(f"--- ACT {a['number']}, SCENE {s['number']} ---\n" + page_text(s, i if n == k else None) for n, a, s in mine)
    said = '\n\n'.join(f"The one outside: {t['asked']}\nYou: {t['answered']}" for t in so_far)
    return [('WHO YOU ARE', says, False),
            ('WHAT YOU KNOW THAT IS KEPT FROM OTHERS', '\n'.join(facts) or 'Nothing.', False),
            ('WHAT YOU WANTED, SCENE BY SCENE', '\n'.join(wants) or 'Nothing yet.', False),
            ('THE PLAY SO FAR AS YOU WERE IN IT', text or 'You have not yet come into the play.', False),
            ('THE TALK SO FAR', said or 'Nothing yet.', False),
            ('WHAT YOU ARE ASKED NOW', asked, False)]


def answer(run, name, k, i, asked, model=MODEL, effort='high', dry=False):
    run = Path(run)
    play = read(run)
    if name not in [p['name'] for p in play['people']]:
        raise ValueError(f'the play file says nothing of {name}: there is no one to answer')
    with one_at_a_time:
        so_far = talk(run, name)
        said = Model(run, model, effort, dry, usage='chat_usage.json').ask(
            f'chat {name}', materials(play, name, k, i, asked, so_far), fill(prompts()['chat'], name=name))
        (run / 'chat').mkdir(exist_ok=True)
        with open(run / 'chat' / f'{name}.jsonl', 'a') as f:
            f.write(json.dumps({'at': [k, i], 'asked': asked, 'answered': said}, ensure_ascii=False) + '\n')
    return said
