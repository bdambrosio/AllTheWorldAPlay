"""What the engine is told of a play above the level of a scene, and who tells it.

The engine asks a Planner these things and knows nothing else of how a play is planned:

  opening()               what is settled before the play: an Opening
  act(number, standing)   one act, just before it is played, written from where the play stands
                          (sim/standing.py): the dict Context.validate_narrative_act describes
  brief(scene)            what the stage manager of a scene is told of why it is there; '' for nothing
  answer(scene, why, standing)   a scene of the act in hand cannot be played as written (the stage manager's
                          word, Context.plan_scene): keep it, write it again, or drop it. Asked once a scene

An act settles each of its scenes: the cast, the place, the hour, the kind, the title, what it is to settle, each
goal, and what it does for the play's longer matters. Nothing below the planner writes any of these again.

How a planner comes to these is its own. What it keeps for itself (a play book's confrontations, say)
goes in Opening.book, which the engine stores and shows in the Director's Chair and never reads: the
form of a play book can change without the engine, or the view of it, changing.

The planner of a play is the play book planner (sim/book_planner.py): the whole play is thought out as a book
before it opens. A play file may name another by W.planner, or ATWAP_PLANNER may; 'book' is the only one there is.
(The house planner, a director, a framework for each act and a playwright, was taken out on 2026-12-19.)
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from datetime import datetime

from sim.trace import trace

PLANNERS = {'book': ('sim.book_planner', 'BookPlanner')}


@dataclass
class Opening:
    question: dict                                 # {'text', 'question', and what else Screenplay.QUESTION_TAGS names}
    standing: bool = False                         # its facts are there to be found (Screenplay.standing)
    facts: list = field(default_factory=list)      # [{'text', 'known_to': [names]}], with 'of' (whose own past it is), 'open' and 'span' where they apply
    things: list = field(default_factory=list)     # [{'thing', 'place' or 'holder', 'touches'}], with 'says', 'looks' and 'fixed' where they apply
    marks: list = field(default_factory=list)      # [{'who', 'looks', 'touches'}]
    events: list = field(default_factory=list)     # [{'at': a datetime or ISO string, 'what': one sentence, 'to': [names]}] (sim/outside.py)
    acts: int = 3                                  # how many carry the story
    closing_act: bool = True                       # whether one more follows them, to close
    style: str = ''                                # how often the world brings a danger on (survival.STYLES); '' leaves it to the director
    frame: dict = field(default_factory=dict)      # {'settles', 'open', 'last'}, or {'standing': the question}
    by: str = ''                                   # the planner's name
    book: dict = field(default_factory=dict)       # the planner's own: kept and shown, never read by the engine


class Planner:
    name = ''

    def __init__(self, context):
        self.context = context
        self.fault = ''     # why act() gave nothing

    async def opening(self) -> Opening:
        raise NotImplementedError

    async def act(self, number, standing):
        """The act as a dict, or None with the reason in self.fault."""
        raise NotImplementedError

    def brief(self, scene) -> str:
        return ''

    async def answer(self, scene, why, standing):
        """The stage manager says this scene cannot be played as written, and why. None: it is played as written;
        'drop': it is not played; or the scene written again, in the form act() gives a scene."""
        return None

    def threads_note(self, scene) -> str:
        """What the scene does for each longer matter of the play that it touches, for whoever writes its
        outcomes and arranges its beats; '' where the planner follows no such matters."""
        return ''


def make(context):
    name = getattr(context, 'planner', None) or os.environ.get('ATWAP_PLANNER') or 'book'
    if isinstance(name, Planner):
        return name
    if name not in PLANNERS:
        raise ValueError(f"planner '{name}' is not one of {', '.join(PLANNERS)}")
    module, cls = PLANNERS[name]
    return getattr(importlib.import_module(module), cls)(context)


def fit(context, opening):
    """The Opening as the engine can use it: each name spelled as the cast has it, each hour a datetime.
    What cannot be used is left out and logged: a planner that gets this wrong is to be put right, not patched here."""
    cast = {c.name.lower(): c.name for c in context.everyone()}
    left_out = []

    def names(listed, of):
        known = [cast[str(n).strip().lower()] for n in listed or [] if str(n).strip().lower() in cast]
        if len(known) < len(listed or []):
            left_out.append({'names': [str(n) for n in listed if str(n).strip().lower() not in cast], 'of': of})
        return known

    for fact in opening.facts:
        fact['known_to'] = names(fact.get('known_to'), fact['text'])
        fact.setdefault('open', False)
    for thing in [t for t in opening.things if not (t.get('place') or t.get('holder'))]:
        opening.things.remove(thing)
        left_out.append({'thing': thing['thing'], 'why': 'it is nowhere and with nobody'})
    events = []
    for e in opening.events:
        try:
            at = e['at'] if isinstance(e['at'], datetime) else datetime.fromisoformat(str(e['at']))
            what = ' '.join(str(e['what']).split())
        except (KeyError, ValueError) as error:
            left_out.append({'event': str(e), 'why': f'{type(error).__name__}: {error}'})
            continue
        to = names(e.get('to'), what)
        if not what or not to or at < context.simulation_time:
            left_out.append({'event': str(e), 'why': 'says nothing' if not what else 'reaches nobody in the play' if not to else 'is before the play begins'})
            continue
        events.append({'at': at, 'what': what, 'to': to, 'fell': None})
    opening.events = sorted(events, key=lambda e: e['at'])
    if left_out:
        trace.event('opening_left_out', by=opening.by, left_out=left_out)
    return opening
