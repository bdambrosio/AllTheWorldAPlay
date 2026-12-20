"""A written play, read back from its run folder into acts, scenes, deeds and lines.

A run folder (write_play.py) holds book.json, act_N.json, actN/scene_K.txt and a copy of the play
file. Nothing here asks a model, and nothing is judged: a scene is screenplay pages, and its
layout alone says what each block is.

    a block is the lines between two blank lines, indentation ignored
    ACT ... / SCENE n: title          the scene's title (the act's is in its plan)
    INT. / EXT. ...                   a heading: the first is the scene's, a later one a move
    NAME, or NAME (CONT'D) / (O.S.)   on a line of its own with lines under it: a speech by NAME;
                                      a line under it wholly in brackets is how it is said
    one short line all in capitals    a mark (LATER); the cuts and fades and END OF ACT are dropped
    anything else                     a deed or a description, told

read() also says what it could not place (a speaker the plans do not name), and counts the words
it kept against the words in the files, so a layout it does not know shows up as a loss.
"""
import ast, json, re
from pathlib import Path

SCENE = re.compile(r'^SCENE\s+\w+\s*[:.\-]\s*(.+)$', re.I)
ACT = re.compile(r'^ACT\s+\w+\s*([:.\-]\s*.+)?$')
HEADING = re.compile(r'^(INT\.?/EXT\.?|EXT\.?/INT\.?|I/E\.?|INT\.|EXT\.)\s')
CUE = re.compile(r"^([A-Z][A-Z0-9 .'\-]{0,34}?)\s*(?:\(([^)]*)\))?$")
DROPPED = re.compile(r'^(END OF (ACT|PLAY).*|THE END\.?|FADE (OUT|IN|TO BLACK)[.:]?|(SMASH |MATCH |HARD )?CUT TO( BLACK)?[.:]|DISSOLVE TO[.:]|BLACKOUT\.?|CURTAIN\.?)$')


def people(play_file):
    """[{'name', 'says'}]: each person the play file defines, with what it says of them, in its order."""
    out = []
    for node in ast.walk(ast.parse(Path(play_file).read_text())):
        if not isinstance(node, ast.Call) or len(node.args) < 2:
            continue
        called = getattr(node.func, 'id', None) or getattr(node.func, 'attr', None)
        name, says = node.args[0], node.args[1]
        if called in ('NarrativeCharacter', 'cast_part') and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in (name, says)):
            out.append({'name': name.value, 'says': ' '.join(says.value.split()), 'line': node.lineno})
    return [{'name': p['name'], 'says': p['says']} for p in sorted(out, key=lambda p: p['line'])]


def scene_items(text, names=()):
    """(title, heading, items): the scene's blocks in order. An item is
    {'kind': 'told', 'text'} | {'kind': 'heading' | 'mark', 'text'} |
    {'kind': 'speech', 'who', 'off' (O.S., V.O. or ''), 'parts': [['say' | 'how', text], ...]}."""
    known = {n.upper(): n for n in names}
    blocks, block = [], []
    for line in [l.strip() for l in text.split('\n')] + ['']:
        if line:
            block.append(line)
        elif block:
            blocks.append(block)
            block = []
    title, heading, items = '', '', []
    for block in blocks:
        while block and (ACT.match(block[0]) or SCENE.match(block[0])):   # may stand alone or head a block
            m = SCENE.match(block.pop(0))
            title = m.group(1).strip() if m else title
        if not block:
            continue
        first = block[0]
        if HEADING.match(first):
            if not heading and not items:
                heading = first
            else:
                items.append({'kind': 'heading', 'text': first})
            block = block[1:]
            if not block:
                continue
            first = block[0]
        cue = CUE.match(first)
        if cue and len(block) > 1 and not first.endswith((':', '.')):
            who = cue.group(1).strip()
            note = (cue.group(2) or '').strip()
            parts, how = [], None
            for line in block[1:]:
                if how is not None or line.startswith('('):   # how it is said, perhaps over more than one line
                    how = (how + ' ' if how else '') + line
                    if line.endswith(')'):
                        parts.append(['how', how.strip('() ')])
                        how = None
                elif parts and parts[-1][0] == 'say':
                    parts[-1][1] += ' ' + line
                else:
                    parts.append(['say', line])
            if how:
                parts.append(['how', how.strip('() ')])
            items.append({'kind': 'speech', 'who': known.get(who, who.title()), 'off': note if re.match(r"^(O\.?S\.?|V\.?O\.?|O\.?C\.?)$", note, re.I) else '', 'parts': parts})
        elif len(block) == 1 and DROPPED.match(first):
            continue
        elif len(block) == 1 and first == first.upper() and len(first) < 60 and re.search('[A-Z]', first):
            items.append({'kind': 'mark', 'text': first})
        else:
            items.append({'kind': 'told', 'text': ' '.join(block)})
    return title, heading, items


def page_text(scene, upto=None):
    """A scene back as plain pages, from its heading and its items (the first `upto` of them, or all):
    what has been played of it so far."""
    out = [scene['heading']] if scene['heading'] else []
    for i in scene['items'][:upto]:
        if i['kind'] == 'speech':
            out.append('\n'.join([i['who'].upper() + (f" ({i['off']})" if i['off'] else '')] + [f'({t})' if kind == 'how' else t for kind, t in i['parts']]))
        else:
            out.append(i['text'])
    return '\n\n'.join(out)


def _words(items):
    return sum(len(i['text'].split()) if 'text' in i else sum(len(t.split()) for _, t in i['parts']) for i in items)


def read(run, play_file=None, book=None):
    """The play in a run folder:
    {'run', 'book', 'people', 'acts': [{'number', 'title', 'plan', 'scenes': [{'number', 'title', 'heading', 'plan', 'items'}]}],
     'notes': [what could not be placed], 'words': {'in_files', 'kept'}}"""
    run = Path(run)
    play_file = Path(play_file) if play_file else run / 'play_file.py'
    book = Path(book) if book else run / 'book.json'
    cast = people(play_file) if play_file.exists() else []
    notes = [] if cast else [f'no play file at {play_file}: nothing is known of the people but their names']
    acts, in_files, kept = [], 0, 0
    for plan_file in sorted(run.glob('act_*.json'), key=lambda p: int(p.stem.split('_')[1])):
        n = int(plan_file.stem.split('_')[1])
        plan = json.loads(plan_file.read_text())
        planned = plan.get('scenes', [])
        names = [p['name'] for p in cast] + [c for s in planned for c in s.get('characters', {})]
        scenes = []
        for file in sorted((run / f'act{n}').glob('scene_*.txt'), key=lambda p: int(p.stem.split('_')[1])):
            k = int(file.stem.split('_')[1])
            text = file.read_text()
            title, heading, items = scene_items(text, names)
            scene_plan = planned[k - 1] if k <= len(planned) else {}
            if not scene_plan:
                notes.append(f'act {n} scene {k} is written but not in the act plan')
            scenes.append({'number': k, 'title': title or scene_plan.get('scene_title', ''), 'heading': heading, 'plan': scene_plan, 'items': items})
            in_files += len(text.split())
            kept += _words(items) + len(heading.split())
            for who in sorted({i['who'] for i in items if i['kind'] == 'speech'} - set(names)):
                notes.append(f'act {n} scene {k}: {who} speaks and is in neither the play file nor the act plan')
        if len(scenes) < len(planned):
            notes.append(f'act {n}: {len(planned)} scenes planned, {len(scenes)} written')
        acts.append({'number': n, 'title': plan.get('act_title', ''), 'plan': plan, 'scenes': scenes})
    return {'run': str(run), 'book': json.loads(book.read_text()) if book.exists() else {}, 'people': cast, 'acts': acts,
            'notes': notes, 'words': {'in_files': in_files, 'kept': kept}}


if __name__ == '__main__':
    import argparse, collections
    ap = argparse.ArgumentParser(description='Read a written play and say what was found.')
    ap.add_argument('run')
    ap.add_argument('--play-file')
    ap.add_argument('--book')
    a = ap.parse_args()
    play = read(a.run, a.play_file, a.book)
    for act in play['acts']:
        for s in act['scenes']:
            kinds = collections.Counter(i['kind'] for i in s['items'])
            said = collections.Counter(i['who'] for i in s['items'] if i['kind'] == 'speech')
            print(f"act {act['number']} scene {s['number']}  {s['title'][:34]:34}  told {kinds['told']:3}  heading {kinds['heading']}  mark {kinds['mark']}  "
                  + ', '.join(f'{w} {c}' for w, c in said.most_common()))
    print(f"words in the files {play['words']['in_files']}, kept {play['words']['kept']}")
    print('\n'.join(play['notes']) or 'nothing unplaced')
