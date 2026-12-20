"""A written play performed: a small local server and one page.

    .venv/bin/python src/writer/perform.py [--port 8020] [--runs DIR]      then open http://127.0.0.1:8020

The page chooses a play file and has it written (write_play.py, run as a program of its own), or
opens a run already in the runs folder. Each scene is played line by line as soon as it is written,
while the writer works on the next. The server holds nothing about the play: everything it tells
the page is read from the run folder at that moment (read_play.py), and where the performance has
got to is kept by the page.

    GET  /                 the page (perform.html)
    GET  /plays            the play files and the runs there are
    POST /run              {"play": "lost"}: a new run, and the writer started on it
                           {"run": "lost-2026..."}: the writer taken up again on a run that stopped
    POST /stop             {"run": ...}: stop the writer this server started on that run
    GET  /state?run=&have= how the writing stands, and the scenes written from number `have` on
    GET  /picture?run=&person=NAME | &scene=K   a portrait, or the picture of scene K (from 0) as it
                           opens: made once by the local picture server and kept in the run folder
                           (pictures.py); 404 where there is no picture server
    GET  /speech?run=&k=&i=   item i of scene k said aloud (voices.py); 404 if it is not a spoken
                           line or there is no ElevenLabs key
    GET  /chat?run=&name=  the talk so far with that person
    POST /chat             {"run", "name", "k", "i", "asked"}: one thing said to a person from outside
                           the play, where the performance stands (chat.py); the answer comes back.
                           It reads the run folder and writes only the run's chat folder: the
                           writer neither sees it nor waits for it.

The writer is started only by POST /run, and only this server's own writer is ever stopped.
"""
import argparse, datetime, json, subprocess, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
import book as setting                      # tools/book.py: the look of the page
import chat
import pictures
import play_page
import voices
from read_play import people, read
from write_play import ACTS, RUNS

PLAYS = HERE.parent / 'plays'
runs_dir = RUNS
writers = {}                                # run name -> the writer process this server started


def play_files():
    out = []
    for f in sorted(PLAYS.glob('*.py')):
        try:
            if people(f):
                out.append(f.stem)
        except SyntaxError:
            pass
    return out


def run_folder(name):
    """The run folder of that name, or None: a name is one folder in the runs folder, nothing else."""
    folder = runs_dir / name
    return folder if name and '/' not in name and not name.startswith('.') and folder.is_dir() else None


def standing(run):
    """How the writing of a run stands, from its files and from the writer if this server started one:
    {'written': bool, 'writing': bool, 'says': a sentence, 'dollars'}."""
    if (run / 'play.txt').exists():
        at = None
    elif not (run / 'book.json').exists():
        at = 'the play book'
    else:
        at = 'the last pages'
        for n in range(1, ACTS + 1):
            plan = run / f'act_{n}.json'
            if not plan.exists():
                at = f'the plan of act {n}'
                break
            planned = len(json.loads(plan.read_text()).get('scenes', []))
            done = len(list((run / f'act{n}').glob('scene_*.txt')))
            if done < planned:
                at = f'act {n}, scene {done + 1}'
                break
    proc = writers.get(run.name)
    writing = proc is not None and proc.poll() is None
    if at is None:
        says = 'The play is written.'
    elif writing:
        says = f'The writer is at work on {at}.'
    elif proc is not None and proc.returncode:
        log = (run / 'writer.log').read_text().strip().split('\n') if (run / 'writer.log').exists() else ['']
        says = f'The writer stopped before {at}: {log[-1][:300]}'
    else:
        says = f'Not being written: it stands before {at}.'
    usage = json.loads((run / 'usage.json').read_text()) if (run / 'usage.json').exists() else {}
    return {'written': at is None, 'writing': writing, 'says': says, 'dollars': usage.get('dollars', 0)}


def state(run, have):
    play = read(run)
    shown = play_page.panels(play)
    count, scenes = 0, []
    for a, act in enumerate(play['acts']):
        for s in act['scenes']:
            if count >= have:
                scenes.append({**shown['scenes'][count], 'items': s['items'], 'heading': s['heading']})
            count += 1
    return {'run': run.name, 'standing': standing(run), 'people': shown['people'], 'acts': shown['acts'], 'scenes': scenes,
            'question': play['book'].get('question', ''), 'notes': play['notes']}


def start(play=None, run=None):
    if run is None:
        if play not in play_files():
            raise ValueError(f'no play file named {play}')
        run = runs_dir / f'{play}-{datetime.datetime.now():%Y%m%d-%H%M%S}'
        run.mkdir(parents=True)
        play_file = PLAYS / f'{play}.py'
    else:
        play_file = run / 'play_file.py'
        if not play_file.exists():
            raise ValueError(f'{run.name} has no play file to go on from')
    if run.name in writers and writers[run.name].poll() is None:
        return run.name
    log = open(run / 'writer.log', 'a')
    writers[run.name] = subprocess.Popen([sys.executable, str(HERE / 'write_play.py'), str(play_file), '--resume', str(run)],
                                         stdout=log, stderr=subprocess.STDOUT)
    return run.name


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, kind='application/json', code=200):
        data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind + ('; charset=utf-8' if kind.startswith(('text', 'application/json')) else ''))
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'max-age=86400' if kind.startswith(('image', 'audio')) else 'no-store')   # a picture, once made, does not change
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == '/':
                page = (HERE / 'perform.html').read_text().replace('/*LOOK*/', setting.CSS + play_page.CSS)
                self.send(page, 'text/html')
            elif url.path == '/plays':
                runs = sorted((d.name for d in runs_dir.iterdir() if d.is_dir() and (d / 'play_file.py').exists()), reverse=True) if runs_dir.is_dir() else []
                self.send({'plays': play_files(), 'runs': runs})
            elif url.path == '/state':
                run = run_folder(q.get('run', ''))
                self.send(state(run, int(q.get('have', 0))) if run else {'error': 'no such run'}, code=200 if run else 404)
            elif url.path == '/speech':
                run = run_folder(q.get('run', ''))
                file = voices.line(run, read(run), int(q['k']), int(q['i'])) if run else None
                self.send(file.read_bytes(), 'audio/mpeg') if file else self.send({'error': 'no voice'}, code=404)
            elif url.path == '/chat':
                run = run_folder(q.get('run', ''))
                self.send({'talk': chat.talk(run, q.get('name', '')) if run and '/' not in q.get('name', '/') else []})
            elif url.path == '/book':                # the book of a run, once made (POST /book makes it)
                run = run_folder(q.get('run', ''))
                file = run / ('play.pdf' if q.get('as') == 'pdf' else 'play.html') if run else None
                if file is not None and file.exists():
                    self.send(file.read_bytes(), 'application/pdf' if file.suffix == '.pdf' else 'text/html')
                else:
                    self.send({'error': 'no book made yet'}, code=404)
            elif url.path == '/picture':
                run = run_folder(q.get('run', ''))
                file = None
                if run:
                    play = read(run)
                    file = pictures.portrait(run, play, q['person']) if 'person' in q else pictures.scene(run, play, int(q.get('scene', -1)))
                self.send(file.read_bytes(), 'image/png') if file else self.send({'error': 'no picture'}, code=404)
            else:
                self.send({'error': 'nothing here'}, code=404)
        except Exception as e:
            self.send({'error': f'{type(e).__name__}: {e}'}, code=500)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0)) or 0) or b'{}')
            if self.path == '/run':
                run = run_folder(body.get('run', '')) if body.get('run') else None
                if body.get('run') and run is None:
                    raise ValueError('no such run')
                self.send({'run': start(play=body.get('play'), run=run)})
            elif self.path == '/chat':
                run = run_folder(body.get('run', ''))
                if run is None:
                    raise ValueError('no such run')
                self.send({'answered': chat.answer(run, body['name'], int(body['k']), int(body['i']), str(body['asked']).strip())})
            elif self.path == '/book':               # the play as a book, with the pictures this run has: no model call
                run = run_folder(body.get('run', ''))
                if run is None:
                    raise ValueError('no such run')
                made = play_page.make(run, say=lambda *a: None)
                self.send({'folder': str(run), 'html': True, 'pdf': bool(made['pdf'])})
            elif self.path == '/stop':
                proc = writers.get(body.get('run', ''))
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                self.send({'stopped': proc is not None})
            else:
                self.send({'error': 'nothing here'}, code=404)
        except SystemExit as e:                      # the model helper stops a program with a sentence; here it is the answer
            self.send({'error': str(e)}, code=502)
        except Exception as e:
            self.send({'error': f'{type(e).__name__}: {e}'}, code=400)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Perform a written play in the browser, as it is written.')
    ap.add_argument('--port', type=int, default=8020)
    ap.add_argument('--runs', help=f'the folder of runs (default {RUNS})')
    a = ap.parse_args()
    runs_dir = Path(a.runs).resolve() if a.runs else RUNS
    runs_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    print(f'Open http://127.0.0.1:{a.port}   (runs in {runs_dir}; Ctrl-C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    for proc in writers.values():           # the writer does not outlive the performance; a run is taken up again from the page
        if proc.poll() is None:
            proc.terminate()
