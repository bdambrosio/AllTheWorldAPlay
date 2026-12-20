"""A written play as one page to read, with a panel for each person beside it, and as a PDF.

    .venv/bin/python src/writer/play_page.py RUN [--title T] [--play-file F] [--book F] [--out DIR]

Writes play.html and play.pdf (by headless Chrome, if installed) into the run folder or DIR.
The text is the play as written, set as a book and not rewritten: an act is a part, a scene is a
chapter, deeds are told and lines are spoken under their speaker's name. Nothing asks a model.

Beside the text, a panel for each person follows the scene being read. What it shows is taken
from two places and labelled so:
    from the page    whether the person is in the scene, and their lines in it
    from the plan    what the act's plan gave them to want in the scene, and what its "knows"
                     says they know as the act opens (which may tell what the play has not yet shown)
    own account      where accounts have been made (accounts.py, RUN/accounts/): how things stand with
                     the person at the end of the last scene they were in, in their own words
A click on a panel opens the rest: what the play file says of the person, their own account, their
wants scene by scene, what they know, and their lines. The plan is the writer's intent, not a
record of the person's mind; the account is the person's own, made from only what they could know,
and may be mistaken as a person is.

The setting of the book (type, page, PDF) is that of tools/book.py.
"""
import argparse, base64, html, io, json, re, string, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book as setting          # tools/book.py: words, number, printed, CSS
from read_play import read

words, number = setting.words, setting.number


def when(iso):
    try:
        return datetime.fromisoformat(iso).strftime('%A %-d %B %Y, %H:%M')
    except (TypeError, ValueError):
        return iso or ''


def picture(run, name, width):
    """A picture already made for this run (pictures/<name>.png), as a data address the page carries in itself; '' if there is
    none. Nothing is made here: a book has the pictures its performance had."""
    file = Path(run) / 'pictures' / f'{name}.png'
    if not file.exists():
        return ''
    try:
        from PIL import Image
        img = Image.open(file).convert('RGB')
        if img.width > width:
            img = img.resize((width, round(img.height * width / img.width)))
        data = io.BytesIO()
        img.save(data, 'JPEG', quality=85)
        return 'data:image/jpeg;base64,' + base64.b64encode(data.getvalue()).decode()
    except ImportError:                      # without Pillow the picture goes in as it is, larger
        return 'data:image/png;base64,' + base64.b64encode(file.read_bytes()).decode()


def title_of(run):
    """'ABetterLife-20261219-...' -> 'A Better Life', as the performance page titles a run."""
    name = re.sub(r'([a-z])([A-Z])', r'\1 \2', Path(run).name.split('-')[0])
    return name[:1].upper() + name[1:]


def speech(item):
    said = ' '.join(f'<em class="how">({words(t)})</em>' if kind == 'how' else '“' + words(t).replace('“', '‘').replace('”', '’') + '”' for kind, t in item['parts'])
    off = f' <em class="how">({html.escape(item["off"])})</em>' if item['off'] else ''
    return f'<p class="line said"><span class="who">{words(item["who"])}</span>{off} {said}</p>'


def chapter(act, scene, count, plate=''):
    out = [f'<section class="chapter" id="a{act["number"]}s{scene["number"]}" data-scene="{count}">',
           f'<figure class="plate"><img alt="" src="{plate}"></figure>' if plate else '',
           f'<p class="count">Chapter {number(count + 1)}</p><h2>{words(string.capwords(scene["title"]) if scene["title"].isupper() else scene["title"])}</h2>']
    if scene['heading']:
        out.append(f'<p class="where">{words(scene["heading"])}</p>')
    opened = False
    for item in scene['items']:
        if item['kind'] == 'speech':
            out.append(speech(item))
        elif item['kind'] == 'told':
            out.append(f'<p class="line{"" if opened else " first"}">{words(item["text"])}</p>')
        else:
            out.append(f'<p class="{"where move" if item["kind"] == "heading" else "aside"}">{words(item["text"])}</p>')
        opened = True
    return '\n'.join([o for o in out if o] + ['</section>'])


def known(plan):
    """The act plan's "knows" as (by person, whole): by person where the plan gave it person by person
    ({name: [{'of', 'how'}]}), and otherwise whole ([{'of', 'text'}]), since who is meant cannot be
    taken out of a sentence without reading it."""
    by, whole = {}, []
    for of, v in (plan.get('knows') or {}).items():
        if isinstance(v, dict):
            for name, how in v.items():
                by.setdefault(name, []).append({'of': of, 'how': str(how)})
        else:
            whole.append({'of': of, 'text': str(v)})
    return by, whole


def panels(play):
    """What the panels show, for the script on the page."""
    scenes, acts = [], []
    made = Path(play['run']) / 'accounts'
    for act in play['acts']:
        by, whole = known(act['plan'])
        acts.append({'number': act['number'], 'title': act['title'], 'knows': by, 'knows_whole': whole})
        for s in act['scenes']:
            lines = {}
            for i in s['items']:
                if i['kind'] == 'speech':
                    lines.setdefault(i['who'], []).append(' '.join(t for kind, t in i['parts'] if kind == 'say'))
            plan = s['plan']
            scenes.append({'id': f'a{act["number"]}s{s["number"]}', 'act': len(acts) - 1, 'number': s['number'], 'title': s['title'],
                           'place': plan.get('location', ''), 'time': when(plan.get('time')),
                           'wants': {n: (c or {}).get('goal', '') for n, c in (plan.get('characters') or {}).items()}, 'lines': lines,
                           'accounts': {f.stem.rsplit('_', 1)[0]: json.loads(f.read_text()) for f in sorted(made.glob(f'*_a{act["number"]}s{s["number"]}.json'))}})
    said = {}
    for s in scenes:
        for who, l in s['lines'].items():
            said[who] = said.get(who, 0) + len(l)
    told = {p['name']: p['says'] for p in play['people']}
    planned = {n for s in scenes for n in s['wants']}
    names = sorted(set(told) | planned, key=lambda n: -said.get(n, 0))   # those the play file or a plan names; a waiter with two lines has no panel
    return {'people': [{'name': n, 'says': told.get(n, ''), 'lines': said.get(n, 0)} for n in names], 'acts': acts, 'scenes': scenes,
            'accounts': any(s['accounts'] for s in scenes)}


CSS = """
main { margin: 0; }
.how { color: var(--soft); font-size: .93em; }
.where.move { margin: .18in 0 .1in; }
.who { cursor: default; }
#cast { display: none; }
@media screen and (min-width: 1150px) {
  main { margin-right: 23rem; }
  #cast { display: block; position: fixed; top: 0; right: 0; width: 23rem; height: 100vh; overflow-y: auto; padding: .9rem .9rem 2rem; background: #ded5c3; border-left: 1px solid #c9bea9; font: 14px/1.45 'Noto Sans', system-ui, sans-serif; color: var(--ink); }
}
#cast h3 { font: 600 12px/1.3 'Noto Sans', system-ui, sans-serif; letter-spacing: .12em; text-transform: uppercase; color: var(--accent); margin: 0 0 .15rem; }
#cast .now { font-size: 13px; color: var(--soft); margin: 0 0 .8rem; }
.card { background: var(--paper); border-radius: 6px; padding: .6rem .75rem; margin-bottom: .6rem; box-shadow: 0 1px 3px rgba(0,0,0,.15); cursor: pointer; }
.card:hover { box-shadow: 0 1px 6px rgba(0,0,0,.3); }
.card.off { opacity: .55; }
.card .name { font: 600 16px/1.2 'Noto Serif Display', Georgia, serif; color: var(--accent); }
.card .state { float: right; font-size: 11px; color: var(--soft); letter-spacing: .04em; }
.card p { margin: .3rem 0 0; }
.card img { float: left; width: 3.4rem; height: 3.4rem; border-radius: 50%; object-fit: cover; margin: 0 .6rem .2rem 0; }
.card::after { content: ''; display: block; clear: both; }
.people { display: flex; flex-wrap: wrap; justify-content: center; gap: 1.5rem 2.5rem; max-width: 34rem; margin: 0 auto 1in; break-inside: avoid; }
.people figure { width: 8.5rem; margin: 0; }
.people img { width: 8.5rem; height: 8.5rem; border-radius: 50%; object-fit: cover; }
.people figcaption { text-align: center; margin-top: .5rem; font: 600 16px/1.2 'Noto Serif Display', Georgia, serif; color: var(--accent); }
.tag { display: inline-block; font-size: 10px; letter-spacing: .08em; text-transform: uppercase; color: var(--soft); border: 1px solid #c9bea9; border-radius: 3px; padding: 0 .3em; margin-right: .35em; vertical-align: 1px; }
.last { font-style: italic; }
dialog { width: min(46rem, 92vw); max-height: 86vh; border: 0; border-radius: 8px; padding: 0; background: var(--paper); color: var(--ink); font: 15px/1.5 'Noto Sans', system-ui, sans-serif; box-shadow: 0 8px 40px rgba(0,0,0,.4); }
dialog::backdrop { background: rgba(38,33,28,.45); }
dialog header { display: flex; align-items: baseline; gap: 1rem; padding: .9rem 1.2rem .3rem; }
dialog header h2 { margin: 0; text-align: left; font-size: 20pt; color: var(--accent); flex: 1; }
dialog header span { font-size: 12px; color: var(--soft); }
dialog button { font: inherit; border: 0; background: none; cursor: pointer; color: var(--soft); padding: .35rem .7rem; border-bottom: 2px solid transparent; }
dialog nav { padding: 0 1rem; border-bottom: 1px solid #ddd3c0; }
dialog nav button.on { color: var(--accent); border-bottom-color: var(--accent); font-weight: 600; }
dialog .body { padding: 1rem 1.2rem 1.4rem; overflow-y: auto; max-height: 62vh; }
dialog .body p { margin: 0 0 .7rem; }
dialog .body h4 { margin: 1rem 0 .3rem; font: 600 12px/1.3 'Noto Sans', system-ui, sans-serif; letter-spacing: .1em; text-transform: uppercase; color: var(--soft); }
dialog .here { background: #f1e6d0; border-radius: 4px; padding: .3rem .5rem; margin: 0 -.5rem .7rem; }
dialog .note { font-size: 13px; color: var(--soft); font-style: italic; }
@media print { #cast, dialog { display: none !important; } main { margin: 0; } }
"""

SCRIPT = """
const D = JSON.parse(document.getElementById('panels').textContent);
const esc = t => String(t).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const cast = document.getElementById('cast'), box = document.getElementById('person');
let at = 0, open = null, tab = 'who';
const face = name => D.faces[name] ? `<img alt="" src="${D.faces[name]}">` : '';
const inScene = (name, s) => name in s.wants || name in s.lines;
const lastSeen = (name, k) => { for (let i = k - 1; i >= 0; i--) if (inScene(name, D.scenes[i])) return D.scenes[i]; return null; };
const label = s => `Act ${D.acts[s.act].number}, scene ${s.number}`;
// the person's latest account at or before scene k: made at the end of a scene, so while scene k is being read it is the one before
const account = (name, k) => { for (let i = k; i >= 0; i--) if (D.scenes[i].accounts[name]) return {scene: D.scenes[i], a: D.scenes[i].accounts[name]}; return null; };

function cards() {
  const s = D.scenes[at];
  cast.innerHTML = `<h3>${label(s)}: ${esc(s.title)}</h3><p class="now">${esc([s.place, s.time].filter(Boolean).join(' · '))}</p>` +
    D.people.map(p => {
      const here = inScene(p.name, s), lines = s.lines[p.name] || [];
      if (!here) { const b = lastSeen(p.name, at); return `<div class="card off" data-name="${esc(p.name)}">${face(p.name)}<span class="state">not in this scene</span><div class="name">${esc(p.name)}</div><p>${b ? 'Last seen in ' + label(b).toLowerCase() + '.' : 'Not yet seen.'}</p></div>`; }
      return `<div class="card" data-name="${esc(p.name)}">${face(p.name)}<span class="state">${lines.length} line${lines.length == 1 ? '' : 's'}</span><div class="name">${esc(p.name)}</div>` +
        (s.wants[p.name] ? `<p><span class="tag">plan</span>${esc(s.wants[p.name])}</p>` : '') +
        (lines.length ? `<p class="last"><span class="tag">page</span>Last says: “${esc(lines[lines.length - 1])}”</p>` : '') +
        (s.accounts[p.name] ? `<p><span class="tag">own account, at its end</span>${esc(s.accounts[p.name].want || '')}</p>` : '') + '</div>';
    }).join('');
}

function person() {
  const p = D.people.find(p => p.name == open), s = D.scenes[at], act = D.acts[s.act];
  const tabs = [['who', 'Who']].concat(D.accounts ? [['account', 'Account']] : [], [['wants', 'Wants'], ['knows', 'Knows'], ['lines', 'Lines']]);
  let body = '';
  if (tab == 'who') body = `<h4>From the play file</h4><p>${esc(p.says) || 'The play file says nothing of this person.'}</p><p class="note">${p.lines} lines in the whole play.</p>`;
  if (tab == 'account') {
    const got = account(p.name, at);
    const parts = [['on_my_mind', 'On my mind'], ['want', 'What I want'], ['kept_back', 'What I keep back'], ['not_sure', 'What I am not sure of']];
    body = !got ? '<p>No account yet: this person has not been in a scene so far.</p>' :
      `<p class="note">${esc(p.name)}'s own account at the end of ${label(got.scene).toLowerCase()}, "${esc(got.scene.title)}"${got.scene == s ? ', the scene being read' : ''}. It was made from only what ${esc(p.name)} could know, and may be mistaken as a person is.</p>` +
      parts.slice(0, 2).map(([k, t]) => `<h4>${t}</h4><p>${esc(got.a[k] || '')}</p>`).join('') +
      '<h4>How I stand with each</h4>' + Object.entries(got.a.people || {}).map(([n, v]) => `<p><b>${esc(n)}.</b> ${esc(v)}</p>`).join('') +
      parts.slice(2).map(([k, t]) => `<h4>${t}</h4><p>${esc(got.a[k] || '')}</p>`).join('');
  }
  if (tab == 'wants') body = '<p class="note">From each act\\'s plan: what the writer gave this person to want in the scene. Up to the scene being read.</p>' +
    D.scenes.slice(0, at + 1).filter(x => x.wants[p.name]).map(x => `<div class="${x == s ? 'here' : ''}"><h4>${label(x)}: ${esc(x.title)}</h4><p>${esc(x.wants[p.name])}</p></div>`).join('') || '<p>No scene so far gives this person a want.</p>';
  if (tab == 'knows') {
    const mine = act.knows[p.name] || [];
    body = `<p class="note">From the plan of act ${act.number}: what is known as the act opens. It is the writer's table, set once an act, so within the act the page may have gone past it.</p>` +
      mine.map(k => `<h4>${esc(k.of)}</h4><p>${esc(k.how)}</p>`).join('') +
      (act.knows_whole.length ? '<p class="note">This act\\'s plan does not say it person by person. The whole table:</p>' + act.knows_whole.map(k => `<h4>${esc(k.of)}</h4><p>${esc(k.text)}</p>`).join('') : '') +
      (!mine.length && !act.knows_whole.length ? '<p>The plan lists nothing as known to this person.</p>' : '');
  }
  if (tab == 'lines') body = `<h4>${label(s)}: ${esc(s.title)}</h4>` + ((s.lines[p.name] || []).map(l => `<p>“${esc(l)}”</p>`).join('') || '<p>No lines in this scene.</p>');
  box.innerHTML = `<header><h2>${esc(p.name)}</h2><span>${label(s)}</span><button data-close>Close</button></header>` +
    `<nav>${tabs.map(([k, t]) => `<button data-tab="${k}" class="${k == tab ? 'on' : ''}">${t}</button>`).join('')}</nav><div class="body">${body}</div>`;
}

cast.addEventListener('click', e => { const c = e.target.closest('.card'); if (c) { open = c.dataset.name; person(); box.showModal(); } });
box.addEventListener('click', e => {
  if (e.target.dataset.tab) { tab = e.target.dataset.tab; person(); }
  else if ('close' in e.target.dataset || e.target == box) box.close();
});
const chapters = [...document.querySelectorAll('section.chapter')];
function follow() {
  const line = window.innerHeight * 0.4;
  let k = 0;
  chapters.forEach(c => { if (c.getBoundingClientRect().top <= line) k = +c.dataset.scene; });
  if (k != at || !cast.innerHTML) { at = k; cards(); }
}
addEventListener('scroll', follow, {passive: true});
follow();
"""


def page(play, title):
    book, shown = play['book'], panels(play)
    scenes = [s for a in play['acts'] for s in a['scenes']]
    said = sum(1 for s in scenes for i in s['items'] if i['kind'] == 'speech')
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           f'<title>{html.escape(title)}</title><style>{setting.CSS}{CSS}</style></head><body><main>',
           f'<section class="title"><h1>{words(title)}</h1><p class="sub">A play in {number(len(play["acts"])).lower()} acts</p>'
           '<p class="house">All the World a Play</p></section>']
    if book.get('question'):
        out.append(f'<section class="epigraph"><p>{words(book["question"])}</p></section>')
    shown['faces'] = {p['name']: face for p in shown['people'] if (face := picture(play['run'], f'person_{p["name"]}', 256))}
    if shown['faces']:
        out.append('<section class="people">' + ''.join(f'<figure><img alt="" src="{face}"><figcaption>{words(name)}</figcaption></figure>'
                                                        for name, face in shown['faces'].items()) + '</section>')
    count = 0
    for act in play['acts']:
        out.append(f'<section class="part"><p class="count">Act {number(act["number"])}</p><h2>{words(act["title"])}</h2></section>')
        for s in act['scenes']:
            out.append(chapter(act, s, count, picture(play['run'], f'scene_{count + 1}', 1024)))
            count += 1
    out.append('<section class="colophon"><p class="count">Colophon</p><h2>About this book</h2>'
               f'<p><em>{words(title)}</em> was written by one writer, a language model, scene by scene: from a play file that gives the people, their '
               'histories and the places; from a plan of the whole play; and from a plan of each act made when the acts before it had been written.</p>'
               f'<p>It runs to {len(play["acts"])} acts and {len(scenes)} scenes, with {said} spoken lines. The text is set here as it was written, '
               'in order, with nothing rewritten; only the layout of a screenplay has been reset as a book, and its cuts and fades left out.</p>'
               f'<p>Made {datetime.now().strftime("%-d %B %Y")} by src/writer/play_page.py from {html.escape(Path(play["run"]).name)}.</p></section>')
    out.append('</main><aside id="cast"></aside><dialog id="person"></dialog>'
               f'<script type="application/json" id="panels">{json.dumps(shown, ensure_ascii=False).replace("</", "<\\/")}</script>'
               f'<script>{SCRIPT}</script></body></html>')
    return '\n'.join(out)


def make(run, title=None, play_file=None, book=None, out=None, say=print):
    """{'html', 'pdf' (None without Chrome), 'notes'}"""
    play = read(run, play_file, book)
    if not play['acts']:
        raise SystemExit(f'no act plans (act_N.json) in {run}')
    for note in play['notes']:
        say('note: ' + note)
    folder = Path(out or run)
    folder.mkdir(parents=True, exist_ok=True)
    html_path = (folder / 'play.html').resolve()
    html_path.write_text(page(play, title or title_of(run)))
    pdf = setting.printed(str(html_path), str(html_path.with_suffix('.pdf')))
    say(f'{html_path}')
    say(pdf or 'no PDF: no Chrome found')
    return {'html': str(html_path), 'pdf': pdf, 'notes': play['notes']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='A written play as a page with a panel for each person, and as a PDF.')
    ap.add_argument('run', help='the run folder of a written play')
    ap.add_argument('--title')
    ap.add_argument('--play-file', help='default: play_file.py in the run folder')
    ap.add_argument('--book', help='default: book.json in the run folder')
    ap.add_argument('--out', help='where to write play.html and play.pdf; default: the run folder')
    a = ap.parse_args()
    make(a.run, a.title, a.play_file, a.book, a.out)
