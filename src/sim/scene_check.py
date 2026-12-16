"""Reading a planned scene against the world, offline.

Nothing in a play calls this. It is for trying a change to the scene planner (Context.plan_scene): the
drafts of some recorded scenes are read, and what is found is judged by a person, since about a quarter
of what it lists is no fault. A fault that keeps coming is put right in what the planner is shown or told.
"""
from sim import record, resolver, stage, world
from sim.trace import trace
from utils import json_reply
from utils.Messages import UserMessage

CHECK = """You keep the world of an improvised play. A scene is about to open, as its planner has written it below. Say what in it is not so in the world as it is. You change nothing: the planner answers for the scene and will put it right.

<world>
{world}
</world>

The stage as the scene opens:
<stage>
{stage}
</stage>

Every thing and trace of the play and where it is, what the written things say, and what has been told:
<things>
{things}
</things>

The cast as the play gives them:
<cast>
{cast}
</cast>

The places of this world, as far as each is from the scene's:
<places>
{places}
</places>

Dangers this world may bring on now: {hazards}

What a scene is held to:
{rules}

The scene:
<scene>
{scene}
</scene>

How to read it:
- A fault is something the world shows otherwise, or that goes against what a scene is held to. Give the words, and what the world shows.
- What the world does not show either way (who once lived here, what is past the trees, what the weather is) is no fault, nor is what the cast have said or promised to one another, which <things> holds only in part. What <cast> says of a person and of what they carry is so, though the world does not hold it yet.
- What the scene names as brought in, or as how someone looks, is not yet in the world: that is what naming it means. It is a fault only where it may not be brought in. What the set-up says is there, and the world does not hold, and is not named, is a fault.
- An ending says what is open and a goal what someone wants: that the world cannot say how it will fall is no fault.
- Look at each before you list it. One that on looking may stand is left out. Most scenes have few or none.

Answer in JSON only:
{{"not_so": [{{"words": "<the words of the scene that cannot stand>", "why": "<what the world shows instead, twenty words at most>"}}]}}
</end>"""


def check_scene(context, draft, scene, cast, hazards=()):
    """What in a scene as its planner has written it is not so in the world: [{'words', 'why'}], [] for
    nothing, or None when the answer could not be read. The stage it is shown is the one the scene opens
    on, with the cast at the scene's place. draft: Context.read_scene."""
    new = draft.get('new_place')
    near = world.called(context, new['at']) if new else None
    if near is not None:
        xy, place = near.xy, f"{new['name']}, a new place {'inside' if new['inside'] else 'beside'} {near.id}: {(new['description'] or new['kind']).rstrip('.')}"
    else:
        xy, place = stage.scene_place(context, draft['location'], cast)
    there = list(cast) + [c for c in stage.supporting_at(context, xy, but=cast)]
    prompt = CHECK.format(world=resolver.world_lines(context), stage=record.of(context, cast[0], there, at=(xy, place)),
                          things=record.account(context, 'planner', people=there) or 'nothing yet', cast=resolver.cast_lines(there),
                          places=stage.gazetteer(context, opens=xy) or 'none listed', hazards=('\n' + '\n'.join(f'- {h}' for h in hazards) if hazards else 'none'),
                          rules=resolver.scene_rules(context), scene=scene_text(draft, place))
    reply = context.llm.ask({}, [UserMessage(content=prompt)], tag='stage.check_scene', temp=0.2, stops=['</end>'], max_tokens=600)
    found = json_reply.parse(reply) if reply else None
    faults = None if not isinstance(found, dict) or not isinstance(found.get('not_so'), list) else [
        {'words': ' '.join(str(n['words']).split()), 'why': ' '.join(str(n.get('why') or '').split())}
        for n in found['not_so'] if isinstance(n, dict) and str(n.get('words') or '').strip()]
    trace.event('scene_checked', title=draft.get('title'), place=place, not_so=faults, unread=faults is None)
    return faults


def scene_text(draft, place=''):
    """A scene as its planner has written it, for the check and for the planner asked again."""
    rows = [f"Title: {draft['title']}", f"Place: {place or draft['location']}", f"Set-up: {draft['setup']}", f"Ending: {draft['ending']}"]
    rows += [f"Goal of {n}: {g}" for n, g in draft['goals'].items() if g]
    rows += [f"Brought in: {b['thing']} ({'with ' + b['holder'] if b['holder'] else 'a part of the place' if b['fixed'] else 'lying there'})" for b in draft['brings']]
    rows += [f"How {s['who']} looks: {s['state']}" for s in draft['shows']]
    rows += [f"Upon the cast as it opens: {draft['danger']}"] if draft['danger'] else []
    return '\n'.join(rows)
