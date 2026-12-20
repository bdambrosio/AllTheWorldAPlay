"""Voices for a performed play: each spoken line said aloud by ElevenLabs in its speaker's voice.

    casting   once for a run, when voice is first wanted: one call to the model (the `cast_voices`
              prompt in method.md) gives each person the play file describes one of the account's
              voices, and one more for people with a line or two whom nobody describes. Kept in
              RUN/voices.json; its call is counted in RUN/voices_usage.json.
    a line    the words spoken (not how they are said), sent once and kept as RUN/audio/<k>_<i>.mp3.

It needs ELEVENLABS_API_KEY, in the environment or ~/.config/secrets.env. Without it there are no
voices and the page plays on in silence. Only lines are spoken; what is told is read.
"""
import json, sys, threading
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from write_play import MODEL, Model, fill, prompts, secret

API = 'https://api.elevenlabs.io/v1'
SPEECH_MODEL = 'eleven_multilingual_v2'
one_at_a_time = threading.Lock()
_voices = None


def key():
    return secret('ELEVENLABS_API_KEY')


def voices():
    """The account's voices: [{'id', 'name', 'says'}], says being what ElevenLabs says of the voice."""
    global _voices
    if _voices is None:
        r = requests.get(f'{API}/voices', headers={'xi-api-key': key()}, timeout=20)
        r.raise_for_status()
        _voices = [{'id': v['voice_id'], 'name': v.get('name', ''),
                    'says': ', '.join(f'{k}: {val}' for k, val in (v.get('labels') or {}).items() if val) + ('. ' + v['description'] if v.get('description') else '')}
                   for v in r.json()['voices']]
    return _voices


def cast_materials(people):
    return [('THE PEOPLE', '\n\n'.join(f"{p['name']}: {p['says']}" for p in people if p['says']), False),
            ('THE VOICES', '\n'.join(f"{v['id']}  {v['name']}. {v['says']}" for v in voices()), False)]


def checked(cast):
    """A casting with every id one of the account's voices; an id that is not is replaced by the first voice."""
    ids = [v['id'] for v in voices()]
    return {'voices': {n: (v if v in ids else ids[0]) for n, v in (cast.get('voices') or {}).items()},
            'others': cast.get('others') if cast.get('others') in ids else ids[0]}


def casting(run, people, model=MODEL, dry=False):
    file = Path(run) / 'voices.json'
    if file.exists():
        return json.loads(file.read_text())
    cast = checked(Model(Path(run), model, 'low', dry, usage='voices_usage.json').ask_json('cast voices', cast_materials(people), fill(prompts()['cast_voices'])))
    file.write_text(json.dumps(cast, indent=1))
    return cast


def line(run, play, k, i):
    """The mp3 of item i of scene k (counted through the play from 0), made now if it is not kept; None if it is not a spoken line or there is no key."""
    run = Path(run)
    file = run / 'audio' / f'{k}_{i}.mp3'
    if file.exists():
        return file
    scenes = [s for a in play['acts'] for s in a['scenes']]
    if not (0 <= k < len(scenes) and 0 <= i < len(scenes[k]['items'])) or scenes[k]['items'][i]['kind'] != 'speech' or not key():
        return None
    item = scenes[k]['items'][i]
    words = ' '.join(t for kind, t in item['parts'] if kind == 'say')
    if not words.strip():
        return None
    with one_at_a_time:
        if file.exists():
            return file
        cast = casting(run, play['people'])
        voice = cast['voices'].get(item['who'], cast['others'])
        r = requests.post(f'{API}/text-to-speech/{voice}', headers={'xi-api-key': key()}, timeout=60,
                          json={'text': words, 'model_id': SPEECH_MODEL, 'voice_settings': {'stability': 0.5, 'similarity_boost': 0.5}})
        if r.status_code != 200:
            raise RuntimeError(f'ElevenLabs answered {r.status_code}: {r.text[:200]}')
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(r.content)
    return file
