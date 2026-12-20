"""What the people of a play have come to, read after each act (docs/director-design.md 1.7).

A play stands on a question, and what is so behind it is settled before it opens by the play's planner
(sim/planner.py). After each act one call here reads the act as it was played and says what of that each
lead has now come to by their own doing, and which matters fell in it. It is kept on the screenplay
(known, and 'fallen' on the matter) and plans nothing.

(The question, tonight's answers to it and what lies behind them were written here too, for the house
planner. That planner is gone, 2026-12-19; the play book settles them, sim/book_planner.py.)
"""
import re

WHOSE = """<standing_question>
{standing}
</standing_question>

Part of the standing question asks what is so. That part you settle tonight, as fact, and the people of the play do not know it. The rest asks what these people do about it. That part is theirs: they answer it in the performance, by what they do, and nothing you write says how, leans toward one way, or sets the terms of it."""

READ = """You are the director of an improvised play. The play stands on a question, written for tonight from its sketch. What is so behind it tonight was settled before the play and is given below; the people of the play did not know it. An act has just been played.

""" + WHOSE + """

<what_is_so>
{facts}
</what_is_so>

<the_act_as_played>
{act}
</the_act_as_played>

<known_before_this_act>
{known}
</known_before_this_act>

Say what, of what is so, the people at the centre of the play have now come to, by what was done, found or said on the stage in this act or before it. Only what the account of the act shows them seeing, finding, reading or being told; nothing they could only have guessed. Say it as they would know it, which may be less than the fact.

These matters were still open as the act began:
{matters}
Say which of them fell in it: what is so was found out by someone at the centre of the play, or a chance at it was plainly passed up for good; a person's own past was told, or refused for good to someone who asked after it. A trace noticed, a hint, or a question turned aside for now has not made a matter fall.

Respond with these lines only:
#knows <name> | <what this person has now come to, one sentence; or nothing yet>   (one line for each of: {leads})
#fallen <the matter's number> | <how it fell, one sentence>   (one line for each that fell; none if none did)
</end>"""


# ------------------------------------------------------------------ reading the replies
def _lines(tag, text):
    return [m.strip() for m in re.findall(rf'^\s*#{tag}\s+(.+?)\s*$', text or '', re.M)]


def _fields(line):
    return [f.strip() for f in line.split('|')]



def _ask(llm, prompt, tag, max_tokens):
    from utils.Messages import UserMessage
    return (llm.ask({}, [UserMessage(content=prompt)], tag=tag, temp=0.7, stops=['</end>'], max_tokens=max_tokens) or '').replace('</end>', '').strip()


def read(context, act_text, leads):
    """After an act: what of what is so each leading person has now come to, and which
    of the matters still open fell in it. Kept on the screenplay (known, and 'fallen' on the matter); {} when it could not be read."""
    from sim.trace import trace
    sp = context.screenplay
    facts = '\n'.join(f"- {f['text']}" for f in sp.facts if not f.get('of'))
    if not facts or not act_text:
        return {}
    known = getattr(sp, 'known', {}) or {}
    standing = [f for f in sp.facts if not f.get('fallen')]
    reply = _ask(context.llm, READ.format(matters='\n'.join(f"{n}. {sp.matter(f)}" for n, f in enumerate(standing, 1)) or 'None.', standing=context.standing_question, facts=facts, act=act_text, leads=', '.join(leads),
                                          known='\n'.join(f'{n}: {k}' for n, k in known.items()) or 'Nothing yet.'), 'director.read', 300)
    for line in _lines('knows', reply):
        f = _fields(line)
        if len(f) > 1 and f[0] in leads and f[1].lower().strip(' .') not in ('nothing yet', 'nothing', 'none'):
            known[f[0]] = f[1]
    fell = []
    for line in _lines('fallen', reply):
        f = _fields(line)
        n = int(f[0].strip(' .')) if f[0].strip(' .').isdigit() else 0
        if 0 < n <= len(standing) and len(f) > 1 and f[1]:
            standing[n - 1]['fallen'] = f[1]
            fell.append({'matter': standing[n - 1]['text'], 'how': f[1]})
    sp.known = known
    trace.event('director_read', known=known, fallen=fell)
    return {'known': known, 'fallen': fell}
