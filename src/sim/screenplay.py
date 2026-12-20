"""The screenplay of a play in progress: one record of what the company has settled above the
level of a scene.

Its parts used to live in loose attributes of the Context, each set by a different function at
a different time (central_narrative, episode, act_frame, act_central_narrative, previous_acts,
previous_scenes, and a 'narrative' that held the last act). The results: plans written before
the episode was framed and at odds with it, a closing act played with the act before's
direction, and prompts about 'previous acts' that were given what had been planned, not what
had happened.

It is settled in this order (Context.create_character_narratives, run_integrated_narrative):

  question   the central dramatic question, as the cast negotiated and the playwright merged it
  frame      what this episode settles, what it leaves open, the image it ends on
  clues      things placed in the world that touch the open question without answering it
  acts       one ActRecord for each act as it comes up: its focus, the act as integrated and
             performed, and what it came to

Nothing here calls a model. The Context fills it in and reads it back.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

KINDS = ('opening', 'middle', 'resolving', 'closing')
QUESTION_TAGS = ('question', 'stakes', 'tension', 'success', 'failure')


@dataclass
class ActRecord:
    number: int                        # 1-based, as shown to the audience
    kind: str                          # one of KINDS
    focus: dict = field(default_factory=dict)   # {'focus', 'stakes', 'roles': {name: role}}
    framework: str = ''                # the act's dramatic framework as the playwright wrote it
    plan: Optional[dict] = None        # the integrated act that is performed
    summary: str = ''                  # what happened: scene wrap-ups and assessed outcomes
    post_state: str = ''               # what the next act starts from
    scenes: list = field(default_factory=list)   # each scene as it was played (Context.run_scene): {'title', 'place', 'from', 'to', 'who', 'matter', 'lines', 'left'}

    @property
    def title(self):
        return (self.plan or {}).get('act_title') or f'Act {self.number}'

    @property
    def performed(self):
        return bool(self.summary)


@dataclass
class Screenplay:
    question: dict = field(default_factory=dict)   # 'text' (as written), QUESTION_TAGS, 'roles': {name: role}
    frame: dict = field(default_factory=dict)      # 'settles', 'open', 'last'
    clues: list = field(default_factory=list)      # [{'thing', 'place', 'touches'}]
    marks: list = field(default_factory=list)      # [{'who', 'looks', 'touches'}]: a trace of a fact on a person, seen by anyone (director's #mark)
    facts: list = field(default_factory=list)      # [{'text', 'known_to': [names], 'open': bool, 'span': (from, by), 'fallen': how}]: what lies behind the play (set_facts)
    standing: bool = False                         # the play stands on a question from its sketch (sim/director.py): its facts are to be found
    known: dict = field(default_factory=dict)      # {name: what that person has come to, of what is so} (director.read)
    threads: list = field(default_factory=list)    # [{'kind': 'found'|'told', 'who', 'what', 'scene'}]: what the play has planted
    act_count: int = 3                             # acts that carry the story
    closing_act: bool = True                       # whether one more follows them, to close
    events: list = field(default_factory=list)     # [{'at', 'what', 'to': [names], 'fell': when it did, or None}]: what comes from outside (sim/outside.py)
    book: dict = field(default_factory=dict)       # {'by': the planner, 'content': its own}: shown in the Director's Chair, read by nobody in the engine
    acts: list = field(default_factory=list)       # [ActRecord], in the order played

    # ----------------------------------------------------------------- the question

    @property
    def question_text(self):
        return self.question.get('text', '')

    def story_for(self, name):
        """The story as an actor is told it: the question, what rides on it, what pulls against
        what, and this actor's own part. Not the other parts, and not how it comes out
        (an actor given 'Joe: Antagonist' and the success scenario played both at once).
        Falls back to the paragraph when the playwright gave no tagged elements."""
        q = self.question
        if not q.get('question'):
            return q.get('text', '')
        role = next((r for n, r in (q.get('roles') or {}).items() if n.lower() == name.lower()), '')
        return '\n'.join(filter(None, [q['question'],
                                       f"What is at stake: {q['stakes']}" if q.get('stakes') else '',
                                       f"What pulls against what: {q['tension']}" if q.get('tension') else '',
                                       f"Your part in the story: {role}" if role else '']))

    # ----------------------------------------------------------------- the acts
    def kind(self, number):
        """What sort of act a number is: the first opens, the last planned act resolves, the
        one after it closes, the rest are the middle."""
        if number > self.act_count:
            return 'closing'
        if number == 1 and self.act_count > 1:
            return 'opening'
        return 'resolving' if number == self.act_count else 'middle'

    def begin_act(self, number):
        act = ActRecord(number=number, kind=self.kind(number))
        self.acts.append(act)
        return act

    @property
    def act(self):
        """The act now being planned or played, or None before the first."""
        return self.acts[-1] if self.acts else None

    def performed(self):
        return [a for a in self.acts if a.performed]

    def so_far(self):
        """What has happened in the acts already played, for whoever plans the next: each act's
        record of events and assessed outcomes, not what was planned for it."""
        return '\n\n'.join(f"Act {a.number}, '{a.title}': {a.summary}" for a in self.performed())

    # ----------------------------------------------------------------- the plan, for the director's chair
    def view(self):
        """The record as plain data for the Director's Chair: what is settled for this
        performance and how far it has been played. Acts are written one at a time, so an act
        not yet reached has no entry; one whose plan is still being written has its focus only."""
        def scene(s):
            people = s.get('characters') or {}
            return {'number': s.get('scene_number'), 'title': s.get('scene_title', ''),
                    'place': s.get('location', ''), 'when': s.get('when') or '',
                    'cast': [{'name': str(name), 'goal': entry.get('goal', '') if isinstance(entry, dict) else ''}
                             for name, entry in (people.items() if isinstance(people, dict) else [])],
                    'setup': s.get('pre_narrative', ''), 'ending': s.get('post_narrative', ''),
                    'played': bool(s.get('wrapup')), 'wrapup': s.get('wrapup', ''),
                    'outcomes': [{'text': o.get('outcome', ''), 'happened': o.get('test') is True}
                                 for o in s.get('outcomes') or [] if isinstance(o, dict)]}
        def act(a):
            plan = a.plan or {}
            return {'number': a.number, 'kind': a.kind, 'title': a.title, 'written': a.plan is not None,
                    'focus': a.focus.get('focus', ''), 'stakes': a.focus.get('stakes', ''),
                    'roles': dict(a.focus.get('roles') or {}),
                    'opens': plan.get('act_pre_state', ''), 'ending': plan.get('act_post_state', ''),
                    'scenes': [scene(s) for s in plan.get('scenes') or [] if isinstance(s, dict)],
                    'played': a.performed, 'summary': a.summary}
        return {'question': dict(self.question), 'frame': dict(self.frame),
                'facts': [dict(f) for f in self.facts], 'clues': [dict(c) for c in self.clues], 'marks': [dict(m) for m in self.marks],
                'threads': [dict(t) for t in self.threads], 'known': dict(self.known),
                'events': [{'at': f"{e['at']:%a %H:%M}", 'what': e['what'], 'to': list(e['to']), 'fell': bool(e['fell'])} for e in self.events],
                'book': dict(self.book), 'closing_act': self.closing_act,
                'act_count': self.act_count, 'acts': [act(a) for a in self.acts]}

    # ----------------------------------------------------------------- the threads

    # ----------------------------------------------------------------- the clues
    # ----------------------------------------------------------------- what lies behind the play
    # The director settles, once, two or three things that are so behind the play: each a single
    # thing that was so before it began, or a standing condition of its world, with who knows it.
    # Clues are traces of them and the director's own plans are written from them; a character who
    # knows one is told it privately; nobody else is told. (Nothing was settled behind the clues:
    # seven piled up in one play with no meaning between them, and in another a father and a
    # daughter gave opposite terms of the same bargain.)

    def matter(self, f, pasts=True):
        """A fact or a past, named as a matter to be put. pasts=False: that it is someone's past, not what it was."""
        return (f"{f['of']}'s own past" + (f": {f['text']}" if pasts else '')) if f.get('of') else f['text']
