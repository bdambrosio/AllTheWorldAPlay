"""Each person's own account of a written play, scene by scene: how things stand with them at the
end of every scene they were in.

    .venv/bin/python src/writer/accounts.py RUN [--people Jean Francoise] [--dry-run]

One call for each person at the end of each scene they were in, kept in RUN/accounts/ as
<Name>_a<act>s<scene>.json; a call already kept is not made again. What is asked is the `account`
prompt in method.md. What the person is given is only what they could know: what the play file says
of them, the play book's hidden facts the book lists them as knowing, what the plans gave them to
want in the scenes they were in, and the text of those scenes. The page (play_page.py) shows the
accounts beside the play. They are never given to the writer.

A person is in a scene if the act's plan casts them in it or they speak in it. Only people the
play file says something of are asked: the rest have nothing to be.
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_play import read
from write_play import MODEL, DryRun, Model, fill, kept, prompts, together

SIDE_BY_SIDE = 6


def present(name, scene):
    return name in (scene['plan'].get('characters') or {}) or any(i['kind'] == 'speech' and i['who'] == name for i in scene['items'])


def materials(play, name, upto):
    """The blocks put before the model for `name` at the end of scene number `upto` (counted through the play)."""
    run = Path(play['run'])
    order = [(a, s) for a in play['acts'] for s in a['scenes']]
    mine = [(a, s) for a, s in order[:upto + 1] if present(name, s)]
    says = next(p['says'] for p in play['people'] if p['name'] == name)
    facts = [f.get('fact', '') for f in play['book'].get('facts', []) if name in (f.get('known_to') or [])]
    wants = [f"Act {a['number']}, scene {s['number']}: {s['plan']['characters'][name].get('goal', '')}"
             for a, s in mine if name in (s['plan'].get('characters') or {})]
    text = '\n\n'.join(f"--- ACT {a['number']}, SCENE {s['number']} ---\n" + (run / f"act{a['number']}" / f"scene_{s['number']}.txt").read_text().strip()
                       for a, s in mine)
    return [('WHO YOU ARE', says, False),
            ('WHAT YOU KNOW THAT IS KEPT FROM OTHERS', '\n'.join(facts) or 'Nothing.', False),
            ('WHAT YOU WANTED, SCENE BY SCENE', '\n'.join(wants) or 'The plan gave you nothing to want in these scenes.', False),
            ('THE PLAY SO FAR AS YOU WERE IN IT', text, False)]


def make(run, model, people=None, say=print):
    play = read(run)
    prompt = prompts()['account']
    told = [p['name'] for p in play['people']]
    names = [n for n in (people or told) if n in told]
    for n in set(people or []) - set(told):
        say(f'note: the play file says nothing of {n}; no account is made')
    order = [(a, s) for a in play['acts'] for s in a['scenes']]
    jobs = []
    for k, (act, scene) in enumerate(order):
        for name in names:
            if present(name, scene):
                label = f'account {name} a{act["number"]}s{scene["number"]}'
                ask = (lambda name=name, k=k, act=act, scene=scene, label=label: model.ask_json(
                    label, materials(play, name, k), fill(prompt, name=name, act=act['number'], scene=scene['number'], title=scene['title'])))
                path = Path(run) / 'accounts' / f'{name}_a{act["number"]}s{scene["number"]}.json'
                jobs.append(lambda path=path, ask=ask: kept(path, ask))
    say(f'{len(jobs)} accounts: {len(names)} people, {len(order)} scenes')
    for i in range(0, len(jobs), SIDE_BY_SIDE):
        together(jobs[i:i + SIDE_BY_SIDE])
    return len(jobs)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Each person's own account of a written play, at the end of every scene they were in.")
    ap.add_argument('run', help='the run folder of a written play')
    ap.add_argument('--people', nargs='+', help='only these people (default: everyone the play file says something of)')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--effort', default='high', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    ap.add_argument('--dry-run', action='store_true', help='make no call; write what the first call would send, and stop')
    a = ap.parse_args()
    run = Path(a.run)
    if not (run / 'play_file.py').exists() or not (run / 'book.json').exists():
        raise SystemExit(f'{run} is not the run folder of a written play (no play_file.py or book.json)')
    model = Model(run, a.model, a.effort, a.dry_run)
    try:
        n = make(run, model, a.people)
    except DryRun as e:
        print(e)
    else:
        print(f"{n} accounts are in {run / 'accounts'} (${model.usage.get('dollars', 0):.2f} for the whole run so far, the play included)")
