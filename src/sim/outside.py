"""What comes from outside the stage at an hour of its own: a notice, a call, a closing.

A planner settles these before the play (sim/planner.py: Opening.events), and the world makes each happen
when the clock reaches it, once. Nobody on stage does it and nobody is asked whether it comes: it is one
event of the play (Context.committing, 'outside'), known to those it reaches, and it stands from then on.
What they do about it is theirs.

Screenplay.events: [{'at': datetime, 'what': one sentence, 'to': [names], 'fell': datetime or None}]

The clock is looked at after each act of a beat and after each beat (where a danger's time is), before a
scene is planned, and when hours pass off stage (Context.move_on). Skipped hours hold nothing else: the
characters did nothing in them (docs/who-decides-what.md).
"""
from __future__ import annotations

from sim import survival
from sim.trace import trace


def due(context, until=None):
    """Those that have not yet happened and will have by `until` (now, when not given), earliest first."""
    until = until or context.simulation_time
    return [e for e in context.screenplay.events if e['fell'] is None and e['at'] <= until]


def when(event):
    return f"{event['at']:%A} {event['at']:%H:%M}"


def note(events):
    """Events for a planner's prompt: when, what, and who knows of it."""
    return '\n'.join(f"- {when(e)}: {e['what']} (known to {', '.join(e['to'])})" for e in events)


def come_due(context, until=None):
    """Whatever is due happens. until: off stage, the hour the play is moving on to; each then happens at its
    own hour. On stage it happens now: the clock has just passed it."""
    fallen = due(context, until)
    now = context.simulation_time
    for event in fallen:
        try:
            if until is not None:
                context.simulation_time = max(now, event['at'])
            _happen(context, event, offstage=until is not None)
        finally:
            context.simulation_time = now
    return fallen


def _happen(context, event, offstage):
    event['fell'] = context.simulation_time
    reached = [c for c in context.everyone() if c.name in event['to']]
    scene = getattr(context, 'current_scene', None) if not offstage else None
    with context.committing('outside'):
        context._enter('event', event['what'], None, reached)
        survival.stands(context, f"{when(event)}: {event['what']}", about=event['to'], known=event['to'])
        # The scene's own account of itself is told to everyone who was in it (its wrap-up): what reached only
        # some of them is left out of it. It stands, and the planners have it from there.
        if scene and set((scene.get('characters') or {})) <= set(event['to']):
            line = f"{context.simulation_time:%H:%M} {event['what']}"
            context.scene_events.append(line)
            context.act_events.append(line)
        context.to_page('', f"    {when(event) + ': ' if offstage else ''}{event['what']}", kind=None, transcript=False)
    trace.event('outside', at=event['at'].isoformat(), fell=event['fell'].isoformat(), what=event['what'], to=event['to'], offstage=offstage)
    context.send_plan()
