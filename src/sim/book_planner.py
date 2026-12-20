"""The play book planner, as a Planner (sim/planner.py): the whole play is thought out from the sketch before
it opens, above the level of a scene, and each act is written from it and from what was really played.

  opening   oppositions, six premises, one chosen, its confrontations, then what comes from outside and what lies
            about; one check and at most one redo. The book is kept in BOOKS. A play played from a saved book
            (ATWAP_BOOK, or W.play_book in a play file: a path) makes no call here
  act       one call just before the act is played: the book, where the play stands (sim/standing.py), and what
            each lead has settled for itself that it is after
  brief     what the scene was made for: the confrontations it puts, and what is new between these people
  answer    a scene the stage manager cannot set as written: one call, which keeps it, writes it again or drops it

What a play book is and how it is written are in book_method.md, read as each play starts: every word the model is
told is there. Here is only the order of the steps, what fills their gaps, and the form the engine needs.

The book holds no acts written ahead: an act planned before the one ahead of it is played presumes what people will
find out and do (the four trial books, 2026-12-16). Each act is added to the book as it is written, to be read in the
Director's Chair; nothing here reads it back, for what was played is in the record.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from sim import stage, survival
from sim.cognitive.perceptualState import SensoryMode
from sim.planner import Opening, Planner
from sim.trace import trace
from utils import json_reply
from utils.Messages import UserMessage

BOOKS = Path.home() / '.local' / 'share' / 'alltheworldaplay' / 'books'
ACTS = 3
KINDS = ('oppositions', 'facts', 'confrontations', 'threads', 'events', 'things')
NEEDS = {'oppositions': ('who', 'why'), 'facts': ('fact', 'known_to'), 'confrontations': ('who', 'matter'), 'threads': ('weight', 'line', 'opens'),
         'events': ('at', 'happens', 'to'), 'things': ('thing',)}

METHOD = Path(__file__).with_name('book_method.md')
_PROMPT = re.compile(r'<!-- prompt: (\w+) -->\n(.*?)\n<!-- end -->', re.S)
_GAP = re.compile(r'<<(\w+)>>')


class Method:
    """The prompts of book_method.md. tell(name, gap=value, ...) is one of them with its gaps filled; a gap with no
    value, or a value with no gap, is an error: the file and this code no longer agree."""
    def __init__(self, path=METHOD):
        text = Path(path).read_text()
        found = _PROMPT.findall(text)
        self.prompts = dict(found)
        if len(found) != text.count('<!-- prompt:') or len(self.prompts) != len(found):
            raise ValueError(f'{path}: a prompt has no end, or two have one name')
        self.mark = hashlib.sha256(text.encode()).hexdigest()[:12]

    def tell(self, name, **gaps):
        text = self.prompts[name]
        if set(_GAP.findall(text)) != set(gaps):
            raise ValueError(f"book_method.md, '{name}': its gaps are {sorted(set(_GAP.findall(text)))}, and {sorted(gaps)} are filled")
        return _GAP.sub(lambda m: str(gaps[m[1]]), text)


class BookPlanner(Planner):
    name = 'book'

    def __init__(self, context):
        super().__init__(context)
        self.book = {}
        self.method = Method()

    # ------------------------------------------------------------------ before the play
    async def opening(self):
        W = self.context
        saved = getattr(W, 'play_book', None) or os.environ.get('ATWAP_BOOK')
        if saved:
            self.book = read(saved)
            trace.event('book_read', path=str(saved))
        else:
            W.message_queue.put({'name': W.name, 'text': '----- writing the play book: a minute or two -----'})
            self.book = await self.write()
            path = save(self.book, trace.run_id)
            trace.event('book_written', path=str(path), method=self.method.mark)
        return as_opening(self.book)

    def kind(self):
        """What kind of play this is, in the play file's own sentence (W.kind_of_play); a plain word where it gives none."""
        return ' '.join(str(getattr(self.context, 'kind_of_play', None) or 'A play for the stage, in the manner its people and setting suggest.').split())

    def sketch(self):
        """What the book is written from: the setting, the people, what each has on its mind, the places and the
        facts of this world, what stands as it opens, the hour."""
        W = self.context
        told = lambda c: ' '.join(' '.join(i.content.split()) for i in c.perceptual_state.current_inputs[SensoryMode.INTERNAL])   # what the play file tells each alone
        minds = '\n'.join(f'{c.name}: {told(c)}' for c in W.everyone() if told(c))
        return (f"{self._people()}\n\n<places>\n{stage.ground(W)}\n</places>\n\n"
                f"<on_each_mind_as_it_opens>\n{minds}\n</on_each_mind_as_it_opens>\n\n<what_stands>\n{survival.stands_note(W)}\n"
                f"The play opens on {W.simulation_time:%A %d %B %Y at %H:%M}.\n</what_stands>")

    async def ask(self, step, book=None, form=lambda d: '', **gaps):
        """One step of the book: the prompt of that name in the method. form(reply) says what is missing from it, '' for nothing; asked once more if so."""
        prompt = (f"{self.method.tell('method', kind=self.kind())}\n\n{self._sketch}\n\n" + (f"<play_book_so_far>\n{_text(book)}\n</play_book_so_far>\n\n" if book else '')
                  + f"{self.method.tell(step, **gaps)}\n\nAnswer with one JSON object and nothing else.\n</end>")
        why = ''
        for attempt in range(2):
            reply = await asyncio.to_thread(self.context.llm.ask, {}, [UserMessage(content=prompt)], tag=f'book.{step}', stops=['</end>'], max_tokens=6000)
            found = json_reply.parse(reply)
            why = form(found) if isinstance(found, dict) else 'the reply was not a JSON object'
            if not why:
                return found
            trace.event('book_refused', step=step, why=why, attempt=attempt + 1)
        raise RuntimeError(f'the play book could not be written: {step}: {why}')

    async def write(self):
        self._sketch = self.sketch()
        listed = lambda kind: lambda d: missing(d, (kind,))
        oppositions = (await self.ask('oppositions', form=listed('oppositions')))['oppositions']
        premises = (await self.ask('premises', {'oppositions': oppositions},
                                   form=lambda d: '' if d.get('premises') and all(isinstance(p, dict) and p.get('question') and not missing(p, ('facts',)) for p in d['premises'])
                                   else 'a premise has no question or no facts'))['premises']
        choice = await self.ask('choose', {'oppositions': oppositions}, premises=_text(premises),
                                form=lambda d: '' if any(str(p.get('n')) == str(d.get('first')) for p in premises) else 'it names none of the premises')
        chosen = next(p for p in premises if str(p.get('n')) == str(choice['first']))
        trace.event('book_chosen', why=choice.get('why', ''), premises=premises, chosen=chosen.get('n'))
        book = {'in_a_sentence': chosen.get('in_a_sentence', ''), 'question': chosen['question'], 'oppositions': oppositions, 'facts': chosen['facts']}
        book['confrontations'] = (await self.ask('confront', book, form=listed('confrontations')))['confrontations']
        threads = await self.ask('threads', book, acts=ACTS, opens=f'{self.context.simulation_time:%A %d %B %Y at %H:%M}',
                                 form=lambda d: missing(d, ('threads',)) or ('' if d.get('runs_until') else "no 'runs_until'")
                                 or ('' if isinstance(d.get('act_hours'), list) and len(d['act_hours']) == ACTS else f"'act_hours' does not give the {ACTS} acts"))
        book.update(threads=threads['threads'], act_hours=threads['act_hours'], runs_until=str(threads['runs_until']))   # when each matter is opened and comes to a head, and when the play ends: the book's, not the play file's
        dangers = bool(survival.dangers(self.context))
        outside = await self.ask('outside', book, form=lambda d: missing(d, ('events', 'things'), may_be_empty=True),
                                 dangers=self.method.tell('outside_dangers', styles='; '.join(survival.STYLES)) if dangers else '',
                                 style=self.method.tell('outside_style') if dangers else '')
        book.update(events=outside.get('events') or [], things=outside.get('things') or [])
        if dangers and outside.get('style') in survival.STYLES:
            book['style'] = outside['style']
        await self.check(book)
        return book

    async def check(self, book):
        """One reading of the whole by someone who did not write it, and one redo of what it finds. What is left
        after that is played: a judge asked again found a fault every time (31 of 36)."""
        faults = (await self.ask('check', book, form=lambda d: '' if isinstance(d.get('faults'), list) else "no 'faults'"))['faults']
        trace.event('book_checked', faults=faults)
        if not faults:
            return
        ids = sorted({str(f.get('at_fault')) for f in faults if isinstance(f, dict)})
        parts = (await self.ask('redo', book, faults=_text(faults), ids=', '.join(ids),
                                form=lambda d: '' if isinstance(d.get('parts'), list) else "no 'parts'"))['parts']
        changed = []
        for part in (p for p in parts if isinstance(p, dict)):
            if part.get('id') == 'Q' and part.get('question'):
                book['question'] = part['question']
                changed.append('Q')
            if part.get('id') == 'S' and part.get('in_a_sentence'):   # the play told in a sentence falls with the facts it tells
                book['in_a_sentence'] = part['in_a_sentence']
                changed.append('S')
            for kind in KINDS:
                for i, old in enumerate(book.get(kind, [])):
                    if old.get('id') == part.get('id') and all(part.get(k) not in (None, '') for k in NEEDS[kind]):
                        book[kind][i] = part
                        changed.append(part['id'])
        trace.event('book_redone', at_fault=ids, changed=changed)

    # ------------------------------------------------------------------ an act
    async def act(self, number, standing):
        W, self.fault = self.context, ''
        # its facts, events and things are in the world now, and are told once, from the record (Standing)
        known = {k: [{a: b for a, b in part.items() if a != 'rests_on'} for part in v] if isinstance(v, list) else v
                 for k, v in self.book.items() if k in ('in_a_sentence', 'question', 'oppositions', 'confrontations', 'threads', 'act_hours', 'runs_until')}
        again = ''
        for attempt in range(2):
            prompt = self.method.tell('act', kind=self.kind(), number=number, acts=W.screenplay.act_count, sketch=self._people(), book=_text(known), standing=standing.text(),
                                      purpose=self.method.tell(f'act_{standing.kind}'), rules='\n'.join(f'- {r}' for r in stage.SCENE_RULES_BY_CLOCK.split('\n')),
                                      places=stage.ground(W) + (f'\n{walks}' if (walks := stage.walks(W)) else ''), body_rule=survival.PLAN_RULE if survival.config(W) else '', again=again) + '\n</end>'
            reply = await asyncio.to_thread(W.llm.ask, {}, [UserMessage(content=prompt)], tag='book.act', stops=['</end>'], max_tokens=6000)
            act = json_reply.parse(reply)
            valid, result = False, 'not a JSON object'
            if isinstance(act, dict):
                act['act_number'] = number
                valid, result = W.validate_narrative_act(act, require_scenes=True)
            if valid and attempt == 0 and (off := self._off_the_map(act['scenes'])):
                valid, result = False, off   # said once, to the one who wrote it; a second answer is played as it is
            if valid:
                W.validate_dates_in_plan(act)
                W.take_focus({'focus': act.get('focus') or '', 'stakes': act.get('stakes') or '',
                              'roles': act['roles'] if isinstance(act.get('roles'), dict) else {}}, act['act_pre_state'])
                self.book.setdefault('acts', []).append({
                    'id': f'A{number}', 'title': act['act_title'], 'focus': act.get('focus') or '', 'to_lose': act.get('to_lose') or {},
                    'scenes': [{'title': s['scene_title'], 'who': list(s['characters']), 'where': s['location'], 'at': f"{s['time']:%A %H:%M}", 'throws_together': s['pre_narrative'],
                                'new': s.get('new') or '', 'confrontations': s.get('confrontations') or [],
                                'threads': s.get('threads') if isinstance(s.get('threads'), dict) else {}} for s in act['scenes']]})
                return act
            self.fault = str(result)
            trace.event('act_refused', act=number, reason=self.fault, attempt=attempt + 1)
            again = self.method.tell('act_again', fault=self.fault)
        return None

    def _off_the_map(self, scenes):
        """What an act's scenes name that this play does not have: a place not listed, a person not of the cast. '' for nothing."""
        from sim import world
        W = self.context
        cast = {c.name for c in W.everyone()}
        for s in scenes:
            if world.place(W, str(s.get('location') or '').strip()) is None:
                return f"scene '{s.get('scene_title')}' is at '{s.get('location')}', which is not one of the places listed, by its exact name"
            strangers = [n for n in s.get('characters') or {} if n not in cast]
            if strangers:
                return f"scene '{s.get('scene_title')}' has {', '.join(strangers)} in it, who is not of the cast"
        return ''

    async def answer(self, scene, why, standing):
        W, act = self.context, (self.book.get('acts') or [{}])[-1]
        form = {k: scene.get(k) for k in ('scene_title', 'location', 'time', 'duration', 'tempo', 'kind', 'characters', 'action_order', 'pre_narrative', 'post_narrative',
                                          'confrontations', 'threads', 'new')}
        form['characters'] = {n: {'goal': (e or {}).get('goal', '')} for n, e in (scene.get('characters') or {}).items() if isinstance(e, dict)}
        prompt = self.method.tell('scene_again', kind=self.kind(), sketch=self._people(), act=_text({k: act.get(k) for k in ('title', 'focus', 'scenes')}),
                                  book=_text({k: self.book.get(k) for k in ('question', 'confrontations', 'threads')}),
                                  scene=json.dumps(form, indent=1, ensure_ascii=False, default=str), why=why, standing=standing.text(), places=stage.ground(W) + (f'\n{w}' if (w := stage.walks(W)) else '')) + '\n</end>'
        reply = await asyncio.to_thread(W.llm.ask, {}, [UserMessage(content=prompt)], tag='book.scene', stops=['</end>'], max_tokens=2500)
        found = json_reply.parse(reply)
        if not isinstance(found, dict):
            return None
        if found.get('drop') is True:
            return 'drop'
        again = found.get('scene')
        if not isinstance(again, dict):
            return None
        valid, checked = W.validate_narrative_act({'act_number': W.screenplay.act.number, 'scenes': [dict(again, scene_number=scene.get('scene_number'))]})
        if not valid or self._off_the_map(checked['scenes']):
            trace.event('scene_answer_unused', why=str(checked if not valid else self._off_the_map(checked['scenes'])))
            return None
        return checked['scenes'][0]

    def _people(self):
        """The setting, the people, and what the play file says they are to each other."""
        W = self.context
        rows = [f"{c.name}{' (a lead)' if c in W.actors else ' (a supporting part)'}: {' '.join((getattr(c, 'original_character', None) or c.character).split())} "
                f"Wants: {'; '.join(d.text for d in (c.drives or [])[:3])}" for c in W.everyone()]
        cast = {c.name for c in W.everyone()}
        ties = [f'{a} is {tie} {b}.' for a, tie, b in W.reference_manager.declared if a in cast and b in cast]
        return (f"<setting>\n{W.initial_state.strip()}\n</setting>\n\n<people>\n" + '\n'.join(rows) + '\n</people>'
                + ('\n\n<what_they_are_to_each_other>\nThese are so, whoever knows it.\n' + '\n'.join(ties) + '\n</what_they_are_to_each_other>' if ties else ''))

    def brief(self, scene):
        ids = scene.get('confrontations') if isinstance(scene.get('confrontations'), list) else []
        put = [c for c in self.book.get('confrontations', []) if c.get('id') in ids]
        lines = [f"- Between {' and '.join(c['who'])}: {c['matter']}"
                 + (f" What giving way would cost: {'; '.join(f'{n}: {w}' for n, w in c['cost_of_giving_way'].items())}" if isinstance(c.get('cost_of_giving_way'), dict) else '')
                 for c in put]
        return '\n'.join(lines + ([f"- New between these people: {scene['new']}"] if scene.get('new') else []) + self._threads(scene))

    def _threads(self, scene):
        """What the scene does for each thread it touches, as the act's writer gave it: one line a thread."""
        does = scene.get('threads') if isinstance(scene.get('threads'), dict) else {}
        lines = []
        for thread in self.book.get('threads') or []:
            what = str(does.get(thread.get('id')) or '').strip().lower()
            head = thread.get('head') if isinstance(thread.get('head'), dict) else None
            later = f"; its head is in act {head.get('act')}" if head else '; it has no head of its own'
            line = ' '.join(str(thread.get('line') or '').split())
            if what == 'head':
                lines.append(f"- '{line}' comes to its head in this scene: it cannot be left as it is, and what each does about it is done here.")
            elif what in ('opens', 'returns'):
                lines.append(f"- '{line}' {'opens' if what == 'opens' else 'comes up again'} in this scene{later}. Here it is brought into view, and what it keeps for its head stays hidden.")
        return lines

    def threads_note(self, scene):
        lines = self._threads(scene)
        return ('What this scene is in the play (its planner\'s; no character knows any of it):\n' + '\n'.join(lines)
                + '\nWhat a thread keeps for a later head is not settled in this scene: whether it comes out is no outcome, and no beat brings it out. '
                  'Something smaller between these people, as the scene\'s ending names it, may be settled.\n') if lines else ''


# ---------------------------------------------------------------------- the book itself
def _text(book):
    return json.dumps(book, indent=1, ensure_ascii=False)


def missing(book, kinds, may_be_empty=False):
    """What these parts of a book lack of what the planner reads in them; '' for nothing."""
    for kind in kinds:
        parts = book.get(kind)
        if not isinstance(parts, list) or not (parts or may_be_empty):
            return f"no '{kind}'"
        for part in parts:
            lacks = [k for k in NEEDS[kind] if not isinstance(part, dict) or part.get(k) in (None, '')]
            if lacks:
                return f"one of '{kind}' has no {' or '.join(repr(k) for k in lacks)}"
            loose = [k for k in ('known_to', 'to', 'who') if k in NEEDS[kind] and not isinstance(part[k], list)]
            if loose:
                return f"'{loose[0]}' in one of '{kind}' is not a list of names"
    return ''


def read(path):
    """A saved book, as it was before its first act. Raises ValueError when it is not one this planner can play."""
    book = json.loads(Path(path).expanduser().read_text())
    why = 'not a JSON object' if not isinstance(book, dict) else "no 'question'" if not book.get('question') else \
        missing(book, ('facts', 'confrontations')) or missing({'events': [], 'things': [], **book}, ('events', 'things'), may_be_empty=True)
    if why:
        raise ValueError(f'{path} is not a play book this planner can play: {why}')
    return {k: v for k, v in book.items() if k != 'acts'}   # an act is written from what is played


def save(book, name):
    BOOKS.mkdir(parents=True, exist_ok=True)
    path = BOOKS / f"{name or datetime.now().strftime('book-%Y%m%d-%H%M%S')}.json"
    path.write_text(_text(book))
    return path


def as_opening(book):
    question = ' '.join(str(book['question']).split())
    return Opening(question={'text': question, 'question': question}, standing=True, frame={'standing': question, 'settles': '', 'open': '', 'last': ''},
                   facts=[{'text': f['fact'], 'known_to': list(f['known_to'])} for f in book['facts']],
                   things=[{'thing': t['thing'], 'touches': t.get('shows') or '', **{k: t[k] for k in ('place', 'holder', 'says') if t.get(k)}} for t in book.get('things') or []],
                   events=[{'at': e['at'], 'what': e['happens'], 'to': list(e['to'])} for e in book.get('events') or []],
                   # what befalls from outside has one owner: the book says how often a danger comes, and where it does not, none does
                   acts=ACTS, closing_act=False, style=book.get('style') or 'quiet', by=BookPlanner.name, book=book)
