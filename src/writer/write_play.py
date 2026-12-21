"""Write a whole play from a play file: one writer, scene by scene.

    python src/writer/write_play.py src/plays/ABetterLife.py

The steps, and everything asked of the model, are in method.md beside this file. This program
holds only the order of the steps, what is put before the model at each, and where results are
kept. Each result is a file in the run's folder; a step whose file is there is not done again,
so a run that stopped is taken up with --resume.

    book_1.json, book_2.json     the draws of the play book
    choice.json                  what each reader made of them, and which was chosen
    book.json                    the chosen book
    act_1.json ...               the plan of each act, written just before the act
    act1/scene_1.txt ...         the scenes
    play.txt                     the play
    usage.json                   calls, tokens and cost

--dry-run makes no call: it writes what would be sent for the first step still to do, and stops.
"""
import argparse
import datetime
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = Path.home() / '.local/share/alltheworldaplay/written'
MODEL = 'claude-opus-5-6'
PRICE = {'in': 4.00, 'out': 20.00, 'cache_write': 5.00, 'cache_read': 0.20}   # dollars a million tokens, Opus 5.6 (the same as 5.5)
ACTS = 3


# ---- the method file ---------------------------------------------------------------------------

def prompts():
    text = (HERE / 'method.md').read_text()
    return {m.group(1): m.group(2).strip('\n') for m in
            re.finditer(r'<!-- prompt: (\w+) -->\n(.*?)<!-- end -->', text, re.S)}


def fill(prompt, **gaps):
    """Every gap in the prompt is filled, and every gap given is in the prompt, or the play stops."""
    wanted = set(re.findall(r'<<(\w+)>>', prompt))
    if wanted != set(gaps):
        raise SystemExit(f'method.md and write_play.py disagree on gaps: prompt has {sorted(wanted)}, program fills {sorted(gaps)}')
    for name, value in gaps.items():
        prompt = prompt.replace(f'<<{name}>>', str(value))
    return prompt


# ---- the model -----------------------------------------------------------------------------------

class DryRun(Exception):
    pass


class Model:
    def __init__(self, run, model, effort, dry, usage='usage.json'):
        # usage: the file the calls are counted in. Whoever is not the writer keeps a count of its own
        # (the chat: chat_usage.json), so that two programs never write one file.
        self.run, self.model, self.effort, self.dry = run, model, effort, dry
        self.usage_file = run / usage
        self.usage = json.loads(self.usage_file.read_text()) if self.usage_file.exists() else {'calls': []}
        self.client = None

    def _client(self):
        if self.client is None:
            import anthropic
            key = secret('ANTHROPIC_API_KEY', 'CLAUDE_API_KEY')
            # with no key the SDK falls back to a sign-in made with `ant auth login`
            self.client = anthropic.Anthropic(api_key=key, max_retries=4) if key else anthropic.Anthropic(max_retries=4)
        return self.client

    def ask(self, label, blocks, prompt):
        """blocks: [(heading, text, cache?)] put before the prompt, in order. Returns the text of the answer."""
        content = []
        for heading, text, cache in blocks:
            block = {'type': 'text', 'text': f'===== {heading} =====\n{text}\n'}
            if cache:
                block['cache_control'] = {'type': 'ephemeral'}
            content.append(block)
        content.append({'type': 'text', 'text': prompt})
        if self.dry:
            out = self.run / f'dry_{label}.txt'
            out.write_text('\n'.join(b['text'] for b in content))
            raise DryRun(f'{label}: what would be sent is in {out} ({sum(len(b["text"]) for b in content)} characters); no call made')
        import anthropic
        try:
            with self._client().beta.messages.stream(
                    model=self.model, max_tokens=64000,   # reasoning and answer together; a book has taken 31,000 and more
                    thinking={'type': 'adaptive'},
                    output_config={'effort': self.effort},
                    betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                    messages=[{'role': 'user', 'content': content}]) as stream:
                reply = stream.get_final_message()
        except anthropic.AuthenticationError:
            raise SystemExit('The Anthropic key was refused. Set ANTHROPIC_API_KEY (or CLAUDE_API_KEY) in ~/.config/secrets.env, or sign in with `ant auth login`.')
        except anthropic.RateLimitError:
            raise SystemExit(f'{label}: still rate limited after retries. Take the run up again later with --resume {self.run}')
        except anthropic.APIStatusError as e:
            raise SystemExit(f'{label}: the API answered {e.status_code}: {e.message}\nTake the run up again with --resume {self.run}')
        except anthropic.APIConnectionError:
            raise SystemExit(f'{label}: no connection to the API. Take the run up again with --resume {self.run}')
        self._count(label, reply)
        if reply.stop_reason == 'refusal':
            raise SystemExit(f'{label}: the model declined to write this ({getattr(reply.stop_details, "category", None)}).')
        if reply.stop_reason == 'max_tokens':
            raise SystemExit(f'{label}: the answer was cut off at the token limit.')
        return ''.join(b.text for b in reply.content if b.type == 'text').strip()

    def ask_json(self, label, blocks, prompt):
        for attempt in (1, 2):
            text = self.ask(label if attempt == 1 else f'{label} (again)', blocks, prompt)
            try:
                return json.loads(text[text.index('{'):text.rindex('}') + 1])
            except ValueError as e:
                reason = str(e)
        raise SystemExit(f'{label}: the answer was not a JSON object, twice ({reason}).')

    def _count(self, label, reply):
        u = reply.usage
        call = {'step': label, 'model': reply.model, 'in': u.input_tokens, 'out': u.output_tokens,
                'cache_write': u.cache_creation_input_tokens or 0, 'cache_read': u.cache_read_input_tokens or 0}
        if reply.model != self.model:
            print(f'  note: {label} was answered by {reply.model}, not {self.model}')
        self.usage['calls'].append(call)
        self.usage['dollars'] = round(sum(c[k] * PRICE[k] for c in self.usage['calls'] for k in PRICE) / 1e6, 2)
        self.usage_file.write_text(json.dumps(self.usage, indent=1))
        print(f"  {label}: {call['in'] + call['cache_write'] + call['cache_read']} in, {call['out']} out; ${self.usage['dollars']:.2f} so far", flush=True)


def secret(*names):
    """The first of these keys that is set, in the environment or else in ~/.config/secrets.env; None if none is."""
    path = Path.home() / '.config/secrets.env'
    found = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        m = re.match(r'\s*(?:export\s+)?(\w+)\s*=\s*(.*)', line)
        if m:
            found[m.group(1)] = m.group(2).strip().strip('\'"')
    return next((v for v in (os.environ.get(n) or found.get(n) for n in names) if v), None)


# ---- the steps -------------------------------------------------------------------------------------

def kept(path, make):
    """The file's contents if it is there; otherwise make it, keep it, and return it."""
    if path.exists():
        return json.loads(path.read_text()) if path.suffix == '.json' else path.read_text()
    made = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made, indent=1, ensure_ascii=False) if path.suffix == '.json' else made)
    return made


def together(jobs):
    """Independent calls, side by side. The first failure is raised once all have finished."""
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(job) for job in jobs]
    return [f.result() for f in futures]


def scenes_of(run, act):
    files = sorted((run / f'act{act}').glob('scene_*.txt'), key=lambda p: int(p.stem.split('_')[1]))
    return [p.read_text() for p in files]


def write_play(play_file, run, model, draws, readers):
    P = prompts()
    # the run keeps the play file it was written from (read_play.py reads the people from it)
    play = ('THE PLAY FILE', kept(run / 'play_file.py', lambda: Path(play_file).read_text()), True)

    # 1. the book, drawn more than once
    method = ('THE METHOD', P['book_method'], False)
    def draw(n):
        return lambda: kept(run / f'book_{n}.json',
                            lambda: model.ask_json(f'book {n}', [play, method], fill(P['book'], draw=n)))
    print(f'The play book, {draws} draw{"s" if draws > 1 else ""}')
    books = together([draw(n) for n in range(1, draws + 1)])

    # 2. readers choose
    def choose():
        if draws == 1:
            return {'chosen': 1, 'readers': []}
        who = P['readers'].splitlines()
        rng = random.Random()
        def read(r):
            order = list(range(1, draws + 1)); rng.shuffle(order)
            letters = {chr(65 + i): n for i, n in enumerate(order)}
            blocks = [play] + [(f'OUTLINE {L}', json.dumps(books[n - 1], indent=1, ensure_ascii=False), False) for L, n in letters.items()]
            got = model.ask_json(f'reader {r + 1}', blocks, fill(P['choose'], reader=who[r % len(who)], count=draws))
            return {'best': letters[got['best']], 'marks': {str(letters[L]): m for L, m in got['marks'].items() if L in letters}, 'why': got.get('why', ''), 'letters': letters}
        votes = together([lambda r=r: read(r) for r in range(readers)])
        score = lambda n: (sum(v['best'] == n for v in votes), sum(v['marks'].get(str(n), 0) for v in votes))
        return {'chosen': max(range(1, draws + 1), key=score), 'readers': votes}
    print('Readers choose a book')
    choice = kept(run / 'choice.json', choose)
    book_json = kept(run / 'book.json', lambda: books[choice['chosen'] - 1])
    book = ('THE PLAY BOOK', json.dumps(book_json, indent=1, ensure_ascii=False), True)
    print(f"  book {choice['chosen']}: {book_json.get('question', '')}")

    # 3. act by act: plan it from what was written, then write its scenes in order
    def written(before_act):
        parts = []
        for a in range(1, before_act):
            parts.append(f'ACT {a}\n\n' + '\n\n'.join(scenes_of(run, a)))
        return '\n\n\n'.join(parts)

    for act in range(1, ACTS + 1):
        last = act == ACTS
        earlier = []
        if act > 1:
            plans = '\n\n'.join(f'ACT {a}\n' + (run / f'act_{a}.json').read_text() for a in range(1, act))
            earlier = [('THE PLANS OF THE EARLIER ACTS', plans, False),
                       ('THE PLAY SO FAR, AS WRITTEN', written(act), True)]
        print(f'Act {act}: the plan')
        plan = kept(run / f'act_{act}.json', lambda: model.ask_json(
            f'act {act} plan', [play, book] + earlier,
            fill(P['plan_act'], act=act,
                 last='; it is the last' if last else '',
                 earlier=' You also have the plans of the earlier acts, and the earlier acts as written.' if act > 1 else '',
                 in_written=' in the acts as written' if act > 1 else '',
                 from_page=', from the page' if act > 1 else '',
                 open=P['open_first'] if act == 1 else P['open_later'],
                 build_on='build on what was actually said and done in the acts as written; ' if act > 1 else '',
                 ends='this act ends the play and brings its question to an answer' if last else 'do not settle or spend what the play book keeps for later acts',
                 last_owes=P['last_owes'] + '\n' if last else '')))
        titles = [s.get('scene_title', '') for s in plan['scenes']]
        print(f"  {plan.get('act_title', '')}: {len(titles)} scenes")
        plan_block = ('THE PLAN OF THIS ACT', json.dumps(plan, indent=1, ensure_ascii=False), False)
        for k, title in enumerate(titles, 1):
            def scene():
                done = scenes_of(run, act)[:k - 1]
                so_far = [(f'ACT {act}, SCENE {i}, AS WRITTEN', s, i == len(done)) for i, s in enumerate(done, 1)]
                if last and k == len(titles):
                    ends = 'This scene ends the play: bring its question to an answer and end it.'
                elif last:
                    ends = 'This act ends the play; do not settle in this scene what the plan keeps for a later one.'
                else:
                    ends = 'Do not settle or spend what the play book keeps for later acts, or the plan for later scenes.'
                return model.ask(f'act {act} scene {k}', [play, book] + earlier[1:] + [plan_block] + so_far,
                                 fill(P['write_scene'], act=act, last=', the last act' if last else '', scene=k, title=title, ends=ends))
            kept(run / f'act{act}' / f'scene_{k}.txt', scene)

    text = (book_json.get('in_a_sentence', '') + '\n\n\n' + written(ACTS + 1)).strip() + '\n'
    (run / 'play.txt').write_text(text)
    return run / 'play.txt'


def main():
    ap = argparse.ArgumentParser(description='Write a whole play from a play file: one writer, scene by scene.')
    ap.add_argument('play_file', help='a play file, for example src/plays/ABetterLife.py')
    ap.add_argument('--draws', type=int, default=2, help='how many play books are drawn (default 2)')
    ap.add_argument('--readers', type=int, default=3, help='how many readers choose among them (default 3)')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--effort', default='high', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    ap.add_argument('--resume', metavar='DIR', help="take up a run that stopped, from its folder")
    ap.add_argument('--dry-run', action='store_true', help='make no call; write what the next step would send, and stop')
    a = ap.parse_args()
    if not Path(a.play_file).exists():
        raise SystemExit(f'no such play file: {a.play_file}')
    if a.draws < 1 or a.readers < 1:
        raise SystemExit('--draws and --readers are at least 1')
    run = Path(a.resume) if a.resume else RUNS / f'{Path(a.play_file).stem}-{datetime.datetime.now():%Y%m%d-%H%M%S}'
    run.mkdir(parents=True, exist_ok=True)
    print(f'Writing {Path(a.play_file).stem} in {run}')
    model = Model(run, a.model, a.effort, a.dry_run)
    try:
        out = write_play(a.play_file, run, model, a.draws, a.readers)
    except DryRun as e:
        print(e)
        return
    print(f"The play is in {out} ({len(out.read_text().split())} words; {len(model.usage['calls'])} calls, ${model.usage.get('dollars', 0):.2f})")


if __name__ == '__main__':
    main()
