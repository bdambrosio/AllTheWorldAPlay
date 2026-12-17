"""The play book planner, as a Planner (sim/planner.py): the whole play is thought out from the sketch before
it opens, above the level of a scene, and each act is written from it and from what was really played.

  opening   oppositions, six premises, one chosen, its confrontations, then what comes from outside and what lies
            about; one check and at most one redo. The book is kept in BOOKS. A play played from a saved book
            (ATWAP_BOOK, or W.play_book in a play file: a path) makes no call here
  act       one call just before the act is played: the book, where the play stands (sim/standing.py), and what
            each lead has settled for itself that it is after
  brief     what the scene was made for: the confrontations it puts, and what is new between these people

The book holds no acts written ahead: an act planned before the one ahead of it is played presumes what people will
find out and do (the four trial books, 2026-12-16). Each act is added to the book as it is written, to be read in the
Director's Chair; nothing here reads it back, for what was played is in the record.
"""
from __future__ import annotations

import asyncio
import json
import os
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
KINDS = ('oppositions', 'facts', 'confrontations', 'events', 'things')
NEEDS = {'oppositions': ('who', 'why'), 'facts': ('fact', 'known_to'), 'confrontations': ('who', 'matter'),
         'events': ('at', 'happens', 'to'), 'things': ('thing',)}

METHOD = """You are writing the play book of an improvised play, made afresh from a sketch before each performance. Scenes are planned and parts are acted by others, later, from what was really played. The aim is a performance as good as a successful Broadway play or short Hollywood comedy.

## The one rule
Write what is so, what happens to people, and what situation they are thrown into. Never write what a person of the play will do, say, choose, admit or feel on stage. Bringing people into the same room is yours; what comes of it is theirs.

## What may be added to the sketch
- What is so behind the play: things already done, lost, hidden, promised or known before it opens, by the people of the sketch.
- What happens from outside the stage at a stated time. No new person who would have to come on stage.
- Nothing that contradicts the sketch or the facts of its world.

## The parts
Every part has an id and lists in `rests_on` the ids of all parts that would have to change for it to stop being true ("sketch" for the sketch).
- **Oppositions** O1..: the people the sketch sets most strongly against each other, or most strongly needing and unable to trust each other, across the whole cast and all sides of the story. From the sketch alone.
- **Premise**: `question`, open, and facts F1..F5. It comes out of who these people are: their own failings, secrets, vanities and hungers, not the rules of an institution. It should draw the separate sides of the story into one. The test is whether someone told it in a sentence would want to see the play.
  A fact is one definite thing that is so, said so exactly that two people who know it would say the same: what was done, by whom, what the paper says, what the fault is. What the play turns on cannot be put right by anyone in an hour's work. `known_to` is everyone who knows all of it as the play opens, and each of them is told it as written: what somebody does not know is never written as a fact, and where one person knows only a part, that part is a fact of its own.
- **Confrontations** C1..C5: the strongest oppositions, made definite by the premise. The matter between them; what each wants of the other that can be given or refused face to face; what it would cost each to give way; what one knows that the other does not; which other confrontations it bears on.
- **Events** W1..W4, at most four. One plain sentence each, something that reaches people and that they can take in at once. It comes from outside the stage: nobody in the cast does it, sends it or notices it. No procedures, conditions or rules.
- **Things** T1..T2, at most two, or none: an object already there as the play opens that shows somebody a fact when they come upon it.
Write short. A part must be understood at one reading.

## Grounds for rejection
Only a fault that would stop a scene from being played:
- **inconsistent**: two named parts, or a part and the sketch, cannot both be so, and a scene turns on it.
- **no freedom**: a scene can take place, or go on, only if somebody makes one particular choice; or the matter in it is already settled.
Loose wording, small matters of timing, and whether it is good are not grounds."""

RESTS = '"rests_on":["ids, or sketch"]'

ACT = """You are writing act {number} of {acts} of an improvised play, just before it is played. Planners of scenes fit each of your scenes to the stage as it opens, and actors play it. The aim is a performance as good as a successful Broadway play or short Hollywood comedy.

## The one rule
Write what situation these people are thrown into. Never write what a person of the play will do, say, choose, admit or feel on stage. Bringing people into the same room is yours; what comes of it is theirs.

{sketch}

<play_book>
{book}
</play_book>
The play book was written before anyone had played. No character knows of it.

<where_the_play_stands>
{standing}
</where_the_play_stands>
This is the record of what was played. Where the book supposed otherwise, the record is what is so. What each lead is privately after is that person's own; where the book guessed another want, the person's own stands.

## This act
{purpose}
- Three to five scenes, each a situation that brings these people together now, for a reason of their own lives that anyone watching would believe.
- In at least one scene two confrontations are in the same room, and somebody there has something to hide from somebody else there.
- The strongest oppositions meet face to face in the course of the play, and not all at the end. Look at who has not yet been in a scene with whom.
- People who meet again do so over something changed since they last met.
- What was played stays played: a thing told, found, handed over or refused is past, and the play goes on from it. A secret that has come out is no longer one.
- Each scene can be played, and the act can go on from it, whichever way the matters in the scenes before it fall.
- What comes from outside happens at its hour whatever anyone does. A scene may be set to catch it or to follow it; no scene makes it happen.
- Only people of the cast are in a scene, and one of the leads is in each.
{rules}

## The hours
Every scene has its own date and hour, at or after now, in order. Between two scenes hours may pass, even a night: nothing is done in them but eating, drinking and resting, and what comes from outside. A scene less than {jump} hours after the one before it follows straight on from it.

## Places
{places}

{body_rule}

## Form
One JSON object:
{{"act_title": "",
 "focus": "<ten to twelve words: what this act is about, as all of them could see it>",
 "stakes": "<ten words: what they stand to gain or lose here, as all of them could see it>",
 "roles": {{"<each lead>": "<what this one brings to the act, ten words; told to that actor alone>"}},
 "to_lose": {{"<each lead>": "<what this one stands to lose now that it did not before>"}},
 "act_pre_state": "<how things stand as it opens, concrete>",
 "act_post_state": "<one or two open matters the act puts, as 'Whether ...' or 'What ...', with no answer>",
 "scenes": [
  {{"scene_title": "",
   "location": "<a place named under Places, exactly>",
   "time": "YYYY-MM-DDTHH:MM:SS",
   "duration": <minutes, 10 to 30>,
   "tempo": "calm" | "tense" | "urgent",
   "kind": "confrontation" | "shared job" | "lull" | "confession" | "play",
   "characters": {{"<Name>": {{"goal": "<one line: what this one wants of another who is there. The want only, not how it is gone about>"}}}},
   "action_order": ["<Name>, once for each turn at leading the scene, in order>"],
   "pre_narrative": "<twenty words: what throws them together here and now>",
   "post_narrative": "<twenty words: the one or two matters the scene is to settle, as 'Whether ...' or 'What ...', so that either answer could be seen or heard on stage, with neither given>",
   "confrontations": ["<ids from the play book that this scene puts>"],
   "new": "<what is different between these people since they last met, or that they have not met>"}}]}}
Every character in a scene is shown its title, pre_narrative and post_narrative, and everyone is shown the focus and the stakes: these say only what all of those people could see or know, never what one of them keeps back. A goal holds nothing its owner does not know.
{again}
Answer with the JSON object and nothing else.
</end>"""

PURPOSE = {
    'opening': "The first act. We meet these people in the middle of what they do and want, at the hour it begins to go wrong. The question of the play is put to nobody yet, but by the end of the act something is open between them that was not.",
    'middle': "The act in which it gets worse. What was played has cost somebody something: start from that. What people have been keeping from each other is now in the same rooms as those they keep it from, and nobody can go back to how it was as the play opened.",
    'resolving': "The last act. It brings what is still open to the place where it must fall, with those it matters to most in the room, and puts the question of the play squarely. Which way it falls is theirs. The last scene leaves room, once it has fallen, to see how these people now stand."}


class BookPlanner(Planner):
    name = 'book'

    def __init__(self, context):
        super().__init__(context)
        self.book = {}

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
            trace.event('book_written', path=str(path))
        return as_opening(self.book)

    def sketch(self):
        """What the book is written from: the setting, the people, what each has on its mind, the places and the
        facts of this world, what stands as it opens, the hour."""
        W = self.context
        told = lambda c: ' '.join(' '.join(i.content.split()) for i in c.perceptual_state.current_inputs[SensoryMode.INTERNAL])   # what the play file tells each alone
        minds = '\n'.join(f'{c.name}: {told(c)}' for c in W.everyone() if told(c))
        return (f"{self._people()}\n\n<places>\n{stage.ground(W)}\n</places>\n\n"
                f"<on_each_mind_as_it_opens>\n{minds}\n</on_each_mind_as_it_opens>\n\n<what_stands>\n{survival.stands_note(W)}\n"
                f"The play opens on {W.simulation_time:%A %d %B %Y at %H:%M}.\n</what_stands>")

    async def ask(self, step, task, book=None, form=lambda d: ''):
        """One step of the book. form(reply) says what is missing from it, '' for nothing; asked once more if so."""
        prompt = (f"{METHOD}\n\n{self._sketch}\n\n" + (f"<play_book_so_far>\n{_text(book)}\n</play_book_so_far>\n\n" if book else '')
                  + f"{task}\n\nAnswer with one JSON object and nothing else.\n</end>")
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
        oppositions = (await self.ask('oppositions', 'Write the oppositions, four to six, strongest first.\n{"oppositions":[{"id":"O1","who":[],"why":"",' + RESTS + '}]}',
                                      form=listed('oppositions')))['oppositions']
        premises = (await self.ask('premises', 'Write six premises for tonight, six different plays and not one told six ways.\n'
                                   '{"premises":[{"n":1,"in_a_sentence":"","question":"","facts":[{"id":"F1","fact":"","known_to":[],' + RESTS + '}]}]}',
                                   {'oppositions': oppositions},
                                   form=lambda d: '' if d.get('premises') and all(isinstance(p, dict) and p.get('question') and not missing(p, ('facts',)) for p in d['premises'])
                                   else 'a premise has no question or no facts'))['premises']
        choice = await self.ask('choose', f"<premises>\n{json.dumps(premises, indent=1, ensure_ascii=False)}\n</premises>\nChoose the one an audience would most want to see, told in a sentence: "
                                "where the matter hurts or delights because of who these people are, the strongest oppositions are forced to face each other, and it can still turn in a third act.\n"
                                '{"first":1,"why":""}', {'oppositions': oppositions},
                                form=lambda d: '' if any(str(p.get('n')) == str(d.get('first')) for p in premises) else 'it names none of the premises')
        chosen = next(p for p in premises if str(p.get('n')) == str(choice['first']))
        trace.event('book_chosen', why=choice.get('why', ''), premises=premises, chosen=chosen.get('n'))
        book = {'in_a_sentence': chosen.get('in_a_sentence', ''), 'question': chosen['question'], 'oppositions': oppositions, 'facts': chosen['facts']}
        book['confrontations'] = (await self.ask('confront', 'Write the confrontations.\n{"confrontations":[{"id":"C1","who":[],"matter":"","wants":{"name":"what, of whom"},"cost_of_giving_way":{"name":""},'
                                                 '"hidden":"who knows what the other does not","bears_on":["C2: how"],' + RESTS + '}]}', book, form=listed('confrontations')))['confrontations']
        dangers = bool(survival.dangers(self.context))
        outside = await self.ask('outside', 'Write what comes from outside, and what lies about as the play opens.'
                                 + (f" Then say how often this world's own dangers should come upon them: {'; '.join(survival.STYLES)}." if dangers else '')
                                 + '\n{"events":[{"id":"W1","at":"YYYY-MM-DDTHH:MM:SS","happens":"one plain sentence","to":["every one of the cast it reaches"],' + RESTS + '}],'
                                 '"things":[{"id":"T1","thing":"two to five words","place":"a listed place, or leave out","holder":"the one of the cast who has it, or leave out","says":"what is written on it, if anything","shows":"F..",' + RESTS + '}]'
                                 + (',"style":""' if dangers else '') + '}', book,
                                 form=lambda d: missing(d, ('events', 'things'), may_be_empty=True))
        book.update(events=outside.get('events') or [], things=outside.get('things') or [])
        if dangers and outside.get('style') in survival.STYLES:
            book['style'] = outside['style']
        await self.check(book)
        return book

    async def check(self, book):
        """One reading of the whole by someone who did not write it, and one redo of what it finds. What is left
        after that is played: a judge asked again found a fault every time (31 of 36)."""
        faults = (await self.ask('check', 'You did not write this play book. Judge it, on the grounds for rejection only. Cite parts by id (the question is Q), say which scene could not be played and why, '
                                 'and name the part where the fault ENTERED. Most parts should pass; if all do, give an empty list.\n'
                                 '{"faults":[{"ground":"inconsistent | no freedom","parts":["ids"],"scene_stopped":"","why":"","at_fault":"one id"}]}', book,
                                 form=lambda d: '' if isinstance(d.get('faults'), list) else "no 'faults'"))['faults']
        trace.event('book_checked', faults=faults)
        if not faults:
            return
        ids = sorted({str(f.get('at_fault')) for f in faults if isinstance(f, dict)})
        parts = (await self.ask('redo', f"These faults were found:\n{json.dumps(faults, indent=1, ensure_ascii=False)}\nRewrite the parts at fault ({', '.join(ids)}) so that each fault is gone at its source, "
                                'and any other part that can no longer stand because of your change. Give each rewritten part whole, in the same form, with the same id, and no longer than it was; '
                                'leave out the parts that stand. The question, if it must change, is {"id":"Q","question":""}.\n{"parts":[]}', book,
                                form=lambda d: '' if isinstance(d.get('parts'), list) else "no 'parts'"))['parts']
        changed = []
        for part in (p for p in parts if isinstance(p, dict)):
            if part.get('id') == 'Q' and part.get('question'):
                book['question'] = part['question']
                changed.append('Q')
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
                 for k, v in self.book.items() if k in ('in_a_sentence', 'question', 'oppositions', 'confrontations')}
        again = ''
        for attempt in range(2):
            prompt = ACT.format(number=number, acts=W.screenplay.act_count, sketch=self._people(), book=_text(known), standing=standing.text(),
                                purpose=PURPOSE[standing.kind], rules='\n'.join(f'- {r}' for r in stage.SCENE_RULES_BY_CLOCK.split('\n')),
                                jump=survival.REAL_JUMP_HOURS, places=stage.ground(W), body_rule=survival.PLAN_RULE if survival.config(W) else '', again=again)
            reply = await asyncio.to_thread(W.llm.ask, {}, [UserMessage(content=prompt)], tag='book.act', stops=['</end>'], max_tokens=6000)
            act = json_reply.parse(reply)
            valid, result = False, 'not a JSON object'
            if isinstance(act, dict):
                act['act_number'] = number
                valid, result = W.validate_narrative_act(act, require_scenes=True)
            if valid:
                W.validate_dates_in_plan(act)
                W.take_focus({'focus': act.get('focus') or '', 'stakes': act.get('stakes') or '',
                              'roles': act['roles'] if isinstance(act.get('roles'), dict) else {}}, act['act_pre_state'])
                self.book.setdefault('acts', []).append({
                    'id': f'A{number}', 'title': act['act_title'], 'focus': act.get('focus') or '', 'to_lose': act.get('to_lose') or {},
                    'scenes': [{'title': s['scene_title'], 'who': list(s['characters']), 'where': s['location'], 'at': f"{s['time']:%A %H:%M}", 'throws_together': s['pre_narrative'],
                                'new': s.get('new') or '', 'confrontations': s.get('confrontations') or []} for s in act['scenes']]})
                return act
            self.fault = str(result)
            trace.event('act_refused', act=number, reason=self.fault, attempt=attempt + 1)
            again = f'\nYour last answer could not be used: {self.fault}. Write the whole act again, corrected.\n'
        return None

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
        return '\n'.join(lines + ([f"- New between these people: {scene['new']}"] if scene.get('new') else []))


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
