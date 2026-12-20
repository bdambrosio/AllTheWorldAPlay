"""Pictures for a written play: a portrait of each person and a picture of each scene as it opens.

Nothing asks a language model. A prompt is put together from the play's own text:
    the style      the play file's image_style line, or a photographic default
    the setting    the first sentence of the play file's description of its world
    a portrait     how the play file first describes the person (its first sentence, name and all);
                   the same person is always asked for with the same seed, so they keep a face
    a scene        its heading in plain words (inside or outside, the place, the part of day) and
                   the description the scene opens with, up to its first spoken line
A picture is made once by the local picture server (the Bonsai server on :4001 if it answers,
else IMAGE_URL, by default :5008) and kept in the run folder under pictures/, with the prompt it
was made from in pictures/prompts.json. With no server answering there is no picture, and the page
goes without.
"""
import ast, json, os, re, threading, zlib
from pathlib import Path

import requests

DEFAULT_STYLE = 'Photorealistic, 35mm film'
BONSAI = os.environ.get('BONSAI_URL', 'http://127.0.0.1:4001')
IMAGE_URL = os.environ.get('IMAGE_URL', 'http://127.0.0.1:5008/generate_image')
IMAGE_BACKEND = os.environ.get('IMAGE_BACKEND', 'bonsai-ternary-gemlite')
NO_WORDS = 'The picture has no writing in it: no caption, no lettering, no signature'   # names in a prompt came out written under the faces
one_at_a_time = threading.Lock()


def of_play_file(play_file):
    """(style, setting) as the play file gives them."""
    style, setting = DEFAULT_STYLE, ''
    for node in ast.walk(ast.parse(Path(play_file).read_text())):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) \
                and any(isinstance(t, ast.Attribute) and t.attr == 'image_style' for t in node.targets):
            style = node.value.value
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', getattr(node.func, 'id', '')) == 'Context' and len(node.args) > 1 \
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
            setting = ' '.join(node.args[1].value.split()).split('. ')[0].rstrip('.')
    return style, setting


def portrait_prompt(style, setting, name, says):
    looks = says.split('. ')[0].rstrip('.')   # with the name: 'Jean Marquart, a hardworking young ...' says a man where the words after do not
    return '. '.join(p for p in (style, f'Head and shoulders portrait of {looks}', f'Setting: {setting}' if setting else '', NO_WORDS) if p) + '.'


def scene_prompt(style, setting, heading, items):
    where = re.sub(r'\([^)]*\)', '', heading)                                   # the date and hour in brackets
    where = re.sub(r'^(INT\.?/EXT\.?|EXT\.?/INT\.?|I/E\.?)\s*', 'Inside and outside, ', where)
    where = re.sub(r'^INT\.\s*', 'Interior, ', where)
    where = re.sub(r'^EXT\.\s*', 'Exterior, ', where)
    where = ', '.join(p.strip().lower() for p in where.split(' - ') if p.strip())
    opening = []
    for item in items:
        if item['kind'] == 'speech' or sum(len(t.split()) for t in opening) > 90:
            break
        if item['kind'] == 'told':
            opening.append(item['text'])
    told = re.sub(r"\b[A-Z][A-Z']{2,}\b", lambda m: m.group(0).capitalize(), ' '.join(opening))   # a screenplay's NAMES in capitals were drawn as captions
    return '. '.join(p.strip().rstrip('.') for p in (style, where[:1].upper() + where[1:], told, f'Setting: {setting}' if setting else '', NO_WORDS) if p.strip()) + '.'


def server():
    """The picture server's url, or None when none answers."""
    try:
        if requests.get(BONSAI + '/healthz', timeout=2).ok:
            return BONSAI + '/generate'
    except requests.RequestException:
        pass
    try:
        requests.get(IMAGE_URL.rsplit('/', 1)[0], timeout=2)    # any answer at all: it is up
        return IMAGE_URL
    except requests.RequestException:
        return None


def made(run, name, prompt, size, seed=None):
    """The picture file run/pictures/<name>.png, made now if it is not there; None with no server or a refusal."""
    folder = Path(run) / 'pictures'
    file = folder / f'{name}.png'
    if file.exists():
        return file
    with one_at_a_time:
        if file.exists():
            return file
        url = server()
        if url is None:
            return None
        try:
            if url.endswith('/generate'):
                w, h = ((int(v) + 31) // 32 * 32 for v in size.split('x'))
                r = requests.post(url, json={'prompt': prompt, 'width': w, 'height': h, 'backend': IMAGE_BACKEND,
                                             'seed': seed if seed is not None else zlib.crc32(prompt.encode())}, timeout=180)
            else:
                r = requests.get(url, params={'prompt': prompt, 'size': size, **({'seed': seed} if seed is not None else {})}, timeout=180)
        except requests.RequestException:
            return None
        if r.status_code != 200 or not r.content:
            return None
        folder.mkdir(exist_ok=True)
        file.write_bytes(r.content)
        notes = folder / 'prompts.json'
        kept = json.loads(notes.read_text()) if notes.exists() else {}
        kept[name] = prompt
        notes.write_text(json.dumps(kept, indent=1, ensure_ascii=False))
        return file


def portrait(run, play, name):
    says = next((p['says'] for p in play['people'] if p['name'] == name), '')
    if not says:
        return None
    style, setting = of_play_file(Path(run) / 'play_file.py')
    return made(run, f'person_{name}', portrait_prompt(style, setting, name, says), '384x384', seed=zlib.crc32(name.encode()))


def scene(run, play, k):
    scenes = [s for a in play['acts'] for s in a['scenes']]
    if not 0 <= k < len(scenes):
        return None
    style, setting = of_play_file(Path(run) / 'play_file.py')
    return made(run, f'scene_{k + 1}', scene_prompt(style, setting, scenes[k]['heading'], scenes[k]['items']), '768x480')
