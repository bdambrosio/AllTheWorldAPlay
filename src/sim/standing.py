"""Where the play stands, for whoever writes its next act (sim/planner.py: Planner.act).

Gathered from the engine's own records at the moment it is asked for; nothing is kept here and no model is
called. Each part is a field, so that a planner may use what it needs; text() is the whole as a prompt reads it.

(The next act used to be written from the act's scene wrap-ups alone: the last four physical results of each
scene, the last four scenes of an act, and the same words given twice. The house planner still reads that,
as `left` and Screenplay.so_far.)
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from sim import outside, record, stage, survival


@dataclass
class Standing:
    number: int         # the act about to be written
    kind: str           # opening, middle, resolving or closing
    now: object         # datetime
    clock: str          # the same in the world's words
    played: list        # [{'number', 'title', 'scenes': [a scene as it was played (ActRecord.scenes)]}]
    met: dict           # {(name, name): 'Act 1, scene 2'}: where two people were last in a scene together
    known: dict         # {name: what that person has come to, of what is so}
    fallen: list        # [{'matter', 'how'}]: what has come out or been settled
    stands: str         # what is so in the world, with who knows it
    promised: str       # what has been promised and not yet done
    things: str         # where things are, and what the written ones say
    where: dict         # {name: the place it is at}
    pursuits: dict      # {name: what that lead is privately after, in its own words}
    fell: list          # what has come from outside so far (Screenplay.events)
    to_come: list       # and what has not yet
    left: str           # how the last act left things, as its wrap-ups have it

    def text(self):
        def scene(s):
            return (f"Scene {s['number']}, '{s['title']}', {s['from']:%A %H:%M} to {s['to']:%H:%M}, at {s['place']}, with {', '.join(s['who'])}."
                    + (f"\n  To settle: {s['matter']}" if s['matter'] else '')
                    + ''.join(f'\n  - {c}' for c in s['came_to']) + ''.join(f'\n  - {gone}' for gone in s['left']))
        acts = '\n\n'.join(f"Act {a['number']}, '{a['title']}'\n" + '\n'.join(scene(s) for s in a['scenes']) for a in self.played)
        parts = [('It is now', self.clock),
                 ('What has been played, and what each scene came to', acts or 'Nothing yet: this is the first act.'),
                 ('Who has been in a scene with whom, and where last', '\n'.join(f"- {a} and {b}: {at}" for (a, b), at in self.met.items())),
                 ('What each has come to know of what lies behind the play', '\n'.join(f'- {n}: {k}' for n, k in self.known.items())),
                 ('What has come out or been settled', '\n'.join(f"- {f['matter']}: {f['how']}" for f in self.fallen)),
                 ('What is so in this world, whoever knows it', self.stands),
                 ('Promised, and not yet done', self.promised),
                 ('Where things are', self.things),
                 ('Where each person is', '\n'.join(f'- {n}: {p}' for n, p in self.where.items())),
                 ('What each lead is privately after (nobody else knows it)', '\n\n'.join(f'{n}:\n{p}' for n, p in self.pursuits.items() if p)),
                 ('What will still come from outside, whatever anyone does', outside.note(self.to_come))]
        return '\n\n'.join(f'{head}:\n{body}' for head, body in parts if body)


def gather(context, left=''):
    sp = context.screenplay
    played = [{'number': a.number, 'title': a.title, 'scenes': list(a.scenes)} for a in sp.acts if a.scenes]
    met = {}
    for a in played:
        for s in a['scenes']:
            for pair in combinations(sorted(s['who']), 2):
                met.pop(pair, None)   # the latest last
                met[pair] = f"Act {a['number']}, scene {s['number']}"
    cast = context.everyone()
    return Standing(number=sp.act.number, kind=sp.act.kind, now=context.simulation_time, clock=stage.clock(context, date=True),
                    played=played, met=met, known=dict(sp.known),
                    fallen=[{'matter': sp.matter(f), 'how': f['fallen']} for f in sp.facts if f.get('fallen')],
                    stands=survival.stands_note(context), promised=record.promised_note(context),
                    things='\n'.join(n for n in (survival.things_note(context, people=cast), survival.writings_note(context, people=cast)) if n),
                    where={c.name: stage.where(context, stage.here(c)).removeprefix('at ') for c in cast},
                    pursuits={c.name: c.pursuit_text() for c in context.actors if getattr(c, 'pursuit', None)},
                    fell=[e for e in sp.events if e['fell']], to_come=[e for e in sp.events if not e['fell']], left=left)
