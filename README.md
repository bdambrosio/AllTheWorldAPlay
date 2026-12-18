## ImprovAI[^1]: All the World's a Play

### Back in development (November 2026)

Version 3.0 of this README said I had probably reached the end of what the architecture could do. I was wrong about that, or at least early. After sixteen months away I came back, ran `lost`, handed the transcript to a writing instructor, and got a C. The characters were not the problem. The play kept contradicting itself: a man offered water he did not have, a boar was struck five times after it had run off, a shoulder was bandaged on a body the world said was unhurt.

So this is an overhaul, in progress. It is now on `main`, and it is not finished. This page says what has changed, what works today, and what does not.

cheers - Bruce

### Version 5: a play book (December 2026)

A performance can now be planned from a play book. Before the play opens, a planner writes the whole play out from the sketch: who is set against whom, what is so behind the play and who knows it, the confrontations that follow, what comes from outside and when, and the things lying about that show a fact. Each act is then written just before it is played, from the book and from what was really played. The book never says what a character will do. It says what situation they are thrown into.

- **The method is one file.** What a play book is and how it is written are in `src/sim/book_method.md`. The planner reads it as a play starts, and the code around it is only a harness. Change the file and the next play is written the new way.
- **Seven calls.** Oppositions, six premises, one chosen, its confrontations, what comes from outside and what lies about, then one reading by a judge that did not write it and one redo of what that judge found, with its reasons.
- **What a hidden thing needs.** A premise has to give its secret four things: someone its coming out would cost, a way to travel that is not its keeper's choice, a reason for those it lies between to meet, and something that makes it matter now.

How far to trust it. Books were compared blind, by Claude Opus on unlabelled copies, on three sketches (`ABetterLife`, `laTerre`, `dilemma`), with the measure written down before each test:

- Two books from the same method and sketch differ a great deal, and one comparison shows nothing. An earlier change that looked like a clear gain on one play was worth nothing over eighteen books.
- The judge and its redo leave a book better: 14 of 18, with 2 worse.
- Premises written to the four needs were preferred to the old ones in 16 of 18 pairs.
- Whole books from those premises were preferred in 11 of 18 pairs, with 5 against and 2 split. I had set 13 as the bar, so this is a lean and not a result.
- One three-act performance has been played from a book. Its second act had the best scene so far and the play as a whole did not work: scenes repeated, and what was hidden never came out. A better book does not yet make a better performance.

It is off unless asked for: `ATWAP_PLANNER=book` (see Running it). The play book is left here for now, and the next work is on how acts are written and played.

### Read one

A performance can now be made into a small book: the text as it was played, an act a part and a scene a chapter, with the pictures shown during the performance. Nothing in it is rewritten.

- *Lost*, a play in four acts, as performed on 23 November 2026: [read it in the browser](https://htmlpreview.github.io/?https://github.com/bdambrosio/AllTheWorldAPlay/blob/main/docs/books/lost-20261123-110149/book.html) or [as a PDF](docs/books/lost-20261123-110149/book.pdf). The HTML file itself is [here](docs/books/lost-20261123-110149/book.html); it holds its own pictures, so it can be saved and opened anywhere.

That performance took an hour and cost about five dollars in model calls.

### Coming next: plays in several parts

That book ends with a woman who will not say what she is hiding from, a tin of store-bought matches in a forest with no roads, and two people who still do not know how they got there. I wanted the next part and there was no way to ask for one: when a performance ends, nothing is kept that it could be picked up from.

So the next piece of work is a performance that continues. At the end of each part the state of the play is written to a readable file (what is so, who knows what, what everyone holds and has promised, the clock). On request, the director reads it and opens the next part: a new question taken from what the last part left open, starting when it judges best. Nothing of this is built yet.

### What it is

ImprovAI is a stage for improvised plays performed by AI actors. Given a short scenario, it:

- builds a cast of cognitively deep characters, each with drives, memory, emotional stance, goals and plans (my main research interest);
- lets each character choose how to act at the Act, Scene, Goal, Task and Action levels;
- coordinates them through a Director into a narrative of acts and scenes;
- lets a human take the Director's chair at any of those levels, for any character.

Underneath is a small simulated world the actors live in. That world is where most of the new work has gone.

![Play screenshot](docs/images/WebworldMain.png)

Older sample replays are at [demo](https://demo.tuuyi.com), with more background in the [slide show](http://www.tuuyi.com). Both predate the overhaul.

### What the overhaul is about

**The world is the authority.** The old engine let every LLM call write freely about the world, then fed that text back to every other call as the situation. Whatever a narrator once wrote was true from then on. The new rule is that the world keeps the record and everything else is held to it.

- **A world that keeps count.** Each play runs in a world (forest, farm, city, lunar base and others) that tracks bodies (thirst, hunger, fatigue, injury), what each character carries, places and what can be done at them, what has been used up, and dangers. What an act does to them is ruled by a model from the world's stated facts, and kept; there is no list of permitted actions.
- **What a line or a deed does is ruled before anyone sees it.** A model is given the stage as the world records it, and what the speaker has lived and been told, and rules what happens: what changes, what cannot be done, and what the page says.
- **A director, and a question.** Before each performance a director writes, from the sketch, the question the play stands on that night, and settles what is so behind it: a few facts, the things that show them, and sometimes one more person who knows a part. What the cast does about it is theirs. Every night gets a different answer, so every night is a different play.
- **New things are made real or refused.** When a plan or the director brings in something new, it is put in the world's own terms and becomes real: an injury is in the body, a pool can be drunk from. A character's own action can produce an ordinary prop (a farmer's sickle) but cannot conjure water, a weapon or a cure. A refusal is followed through: the actor is told, bystanders see a failed try, and the page shows what happened instead of what was meant.
- **Plans are fitted to the play as it stands.** Each scene is written again just before it is played, for where the cast is, what time it is and what their bodies need.
- **Speech is held to what a speaker must know.** A character may be wrong about the world and may lie on purpose. If it is mistaken about its own hands, its own body or what it is doing, the actor is asked once whether it meant it. What it then says stands, and no claim is taken for fact.
- **One continuous clock and stage.** Scenes follow one another in place and time. Walking takes time and is shown. Nobody is teleported back to a spring they left an hour ago.
- **Drives that move with events.** What a character takes in raises or eases its drives, one appraisal per turn.

**Measurement.** Every run writes a trace of what was said, done, settled and checked. Tools in `tools/` run a play headless, score it, and put it in front of LLM judges. I also grade by hand: paste a transcript to a model with the instruction to grade as an instructor in a beginning creative writing class.

### Where it stands

On that informal instructor scale, three drafts of `lost` over the course of this work went C, C+, B. That is one play, one grader and a handful of runs, so read it as a direction and not a result.

What is better:

- Needs are met once and stay met. Things stay with whoever holds them.
- Scene set-ups match where the characters actually are.
- The two leads sound like different people.
- A danger scene now holds together, in the one run where I have watched one closely.

What is not done:

- The plays are quiet. Coherence came partly from less happening. The director may now bring on a real danger, rarely, and that is new and lightly tested.
- The clock moves slowly. A play that wants a night often ends in the early afternoon.
- Outcome lines and act summaries shown to the audience are still unchecked model text.
- The checks make mistakes of their own, in both directions. Most of the recent work has been finding those.
- A performance cannot be continued (see above).
- Only `lost`, `bellona`, `laTerre`, `ABetterLife` and `VaccumLine` have been run on the current code. The other plays have not.
- Model calls think before they answer, except the simple mechanical ones. How much that helps has not been measured.
- The containers and the hosted demo are from the old version.

### Running it

The current setup is a local image server, the Python backend and the React UI, with hosted models. It has been run on one machine, mine. Expect to adjust things.

Three models share a play, set in `src/plays/config.py`:

- Claude Sonnet 5.5 (`CLAUDE_API_KEY` or `ANTHROPIC_API_KEY`) plans the play, rules on its set-ups, deeds and lines, and decides what each character does with its turn in a conversation;
- GLM-5.3 on Fireworks (`FIREWORKS_PROJECT_KEY`) says most of the lines, knowing only what the turn is to do, the character's voice and the talk so far;
- GLM-5.3-Flash, also on Fireworks, does the rest of each part.

`ATWAP_LLM=vllm ./start-local.sh` plays the parts on a local model instead (an OpenAI-compatible server on port 5000), and with `ATWAP_PLAN_LLM=same ATWAP_LINE_LLM=none ATWAP_DIRECTOR_LLMS=vllm` as well that model does everything, so no keys are needed; the plays are much weaker that way.

`ATWAP_PLANNER=book ./start-local.sh` has the whole play thought out as a play book before it opens (a minute or two), and each act written from the book and from what was really played; the book is shown in the Director's Chair and kept in `~/.local/share/alltheworldaplay/books/`. `ATWAP_BOOK=<path>` with it plays a saved book. `ATWAP_SEED=<seed>` repeats a performance's dice (the seed is in its trace), not the models' words.

You need:

- the keys above in `~/.config/secrets.env`;
- a GPU with room for the image server (FLUX.2-klein, about 8 GB, or a Bonsai image server already running on :4001), or `NO_IMAGES=1` for grey placeholders;
- Python 3.13 and `uv`, Node and npm.

```
git clone https://github.com/bdambrosio/AllTheWorldAPlay.git
cd AllTheWorldAPlay

uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r src/requirements-local.txt
(cd src/sim/webworld && npm install)

NO_TTS=1 ./start-local.sh        # image server :5008 (or Bonsai, if up), backend :8010, UI :3000
```

Then open http://localhost:3000, click Plays, pick a play, Load, and Run. Planning the first act takes a minute or two before anything appears.

- `start-local.sh` reads API keys from `~/.config/secrets.env` if that file exists. `ELEVENLABS_API_KEY` enables voices; `NO_TTS=1` runs without them. Its warning about no server on port 5000 can be ignored when the parts are played by a hosted model.
- The other providers listed in `src/plays/config.py` (Gemini, Grok, OpenRouter and others) worked in version 3.0 and have not been tried since the overhaul.
- **Make Book** in the control panel makes the book of the loaded run and shows where it is.
- The older full install (`src/requirements.txt`, the Dockerfiles) is out of date.

### Using the UI

- **Step** plays one beat; **Run** goes on from beat to beat; **Pause** stops when the beat being played is over. The line under the buttons says where the play stands.
- The tabs at upper left show each actor. **Explore** opens a deeper view of that actor's state, including a chat tab: what you ask there is answered outside the play, and nobody in it hears.
- The **Director's chair** at lower right lets you decide in the engine's place: acts and scenes for the whole cast, goals and actions for each actor (tasks too, in a play without a plan). The play stops and asks you; after ten minutes without an answer it goes on with its own choice. Its **Plan** tab shows what the director has settled and how far it has been played.
- **Refresh** brings the characters and the plan back after the page has been reloaded.
- Loading and saving the characters' memories is switched off for now (`src/sim/webworld/src/features.js` says why).
- If you don't like how a play is going, reload it. Every run is different.

### Plays and worlds

Plays are short Python files in `src/plays/`: the characters, their drives, an opening situation, and the world they are in. Worlds are in `src/plays/scenarios/` and give its places, how they lie, and the facts that hold there.

```
S = NarrativeCharacter("Samantha", """Samantha, a healthy, dark-haired young woman in grey hiking pants and a blue pendleton shirt.
You love the outdoors and hiking.
You are intelligent, introspective, philosophical and a bit of a romantic.
You have a uncomfortable history, maybe it is just as well you don't remember it.
You are wary of strangers.""", server_name=server_name)

S.set_drives([
    "solve the mystery of how they ended up in the forest. Find a way back home.",
    "adventure, excitement, and the thrill of the unknown.",
    "love and belonging, including home, acceptance, friendship, trust, intimacy."
])

W = context.Context([S, J],
    """A temperate, mixed forest-open landscape with no buildings, no roads, no other signs of humanity.
    It is a early morning on what seems like it will be a warm, sunny day.
    Two people are standing in the middle of the forest, looking around in confusion.""",
    start_time='2024-06-15T07:00:00',
    scenario_module=forest,
    server_name=server_name)
```

### Tools

All of these read the run trace, written to `~/.local/share/alltheworldaplay/logs/traces/`.

- `tools/smoke_run.py`: run a play headless against a running stack for a set time; reports errors and model-call counts.
- `tools/score_play.py`: a scorecard from a trace, with no model calls.
- `tools/judges.py`: LLM judges over scenes and whole plays.
- `tools/compare_runs.py`, `tools/batch_run.py`: compare runs and conditions, including with features switched off.
- `tools/book.py`: the book of a run, as one HTML file and a PDF.

### Why

- A testbed. For a play to be interesting, its actors have to stay interesting for longer than a chatbot does. That is my test for whether the cognitive side is worth anything.
- Curiosity. Why does a simulated mind do what it does? The UI shows most of an actor's state at any moment (drives, emotions, plans, what it thinks of the others), and you can ask it.
- Writing your own plays and seeing what the cast makes of them.
- It is fun.

This is alpha software from one developer. It is not clone-and-run. If you try it and hit a hardcoded path or a broken play, post an issue and I will work on it. Ideas and PRs are welcome.

[^1]: An Improvisational AI Theater. If the term is someone's trademark, let me know.
