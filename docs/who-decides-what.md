# Who decides what

*Approved 2026-12-16; the scene rows changed 2026-12-19, when the act was made the one writer of a scene and the house planner was taken out. Rows marked (built) are in the engine; the others are to come, in the order below.* It puts the model in `performance-model.md` ("everyone proposes; only the world disposes") to each thing the engine keeps.

**The rule.** Each thing has one owner and is written in one place. Everyone else reads it there. Someone who finds it wrong says so to the owner, who answers once; nobody overrules it or keeps a copy. Code may work out a consequence (a part of the day into a clock time), never a second opinion.

**The owners.** The *play file* (what the author states). The *play book* (what lies behind tonight's play and when each matter is put, settled before it opens: `sim/book_planner.py`). The *act's writer* (the act's scenes, each settled whole: who, where, when, what it is to settle, what each wants, what it does for the play's threads). The *stage manager* (how a scene opens as things now stand: `Context.plan_scene`). The *actors* (what a character says, tries and thinks). The *world* (what is so).

**Spheres.** These lie one inside another: play file, play book, act, scene, beat, actor. What a larger one settles, a smaller one does not write again or leave out. The exceptions are the world's: an hour that has passed, a walk that takes time, a deed that fails, a person who is not there, a danger on the cast; and what no larger sphere settles at all: which way a matter falls, what a person keeps back, whether a person leaves.

| What | Who decides today | Proposed owner | The others |
|---|---|---|---|
| **A scene's hour** (built) | Was five: the plan's part of the day, its clock time, the stage manager, a limit per act, the running clock | **Act planner** | Code turns it into a time. It gives way only to the clock and to a danger on the cast |
| **Hours that are skipped** (built) | Planners took it that ordinary work was done; the world said nothing happened | **World**: nothing happened in them but food, drink and rest, and what comes from outside at its own hour | No ruling is asked. A promise made for those hours stays open, and the scene planner is told so |
| **Which scenes, their order, what the act is to settle** (built) | Was three: the act planner; the scene planner, which could drop a scene; a rewriter, which could replace one | **Act's writer** | The stage manager may report that a scene cannot be played as written, or that all it was for is already settled; the act's writer is asked once and keeps it, writes it again or drops it (`Planner.answer`) |
| **A scene's cast, place, hour, title, ending and goals** (built 2026-12-19) | Was two: the act's writer, and the scene planner, which wrote place, title, ending and goals again (a scene set at a kitchen table was played in a wheat field) | **Act's writer** | Played as written. A place or a person the play does not have is said to the writer once, as the act is written |
| **How a scene opens, and what each actor is told its character does not know** (built) | The scene planner, with the rest | **Stage manager**, from the act's set-up and where things now stand | It writes by one text of what a set-up may have in it (`resolver.SCENE_RULES`), and what it writes is played: nothing reads it over |
| **What a character will choose in a scene** (built) | Was two: a choice made for the character before the scene and told to its actor, and the ending, kept open | **Actor**, in the scene | Nothing is asked of a character before the scene: what it is privately after, settled before each act, is told to the act's writer, who gives the goal |
| **What people carry and what lies where, as the play opens** | Play file, director, equipping step | **Play file**; the equipping step adds only what it leaves out | The director places clues |
| **The same, once it has opened** | The world, but the page and the record can differ (the ledger "on the desk" that was "not here") | **World** | A set-up asks for a thing; it is there only if the world grants it, and then for everyone |
| **Going out of a scene** (built) | Was three: the actor's mark, the world's ruling, and a rule that held exits while beats were left | **Actor** says what it does; **world** says from that whether it is here, away until about a time, or gone | No separate mark and no hold. Code does the rest: the beats of someone away wait, and what the errand came to is ruled once, when they are back: the deed that goes out is ruled only up to the door, and one errand is one deed, whoever went along |
| **What a deed comes to** (built) | The actor wrote deed and line together, and the world ruled on both at once | **World**, on the deed, before the line is spoken | The actor says what is tried. Where it cannot be done the actor is told; in a reply, it answers once more |
| **What a line claims** (built) | The speaker; the world rewrote what the stage did not bear out (39 lines in 461) | **Actor**: a line stands as said | It is never taken for what is so. One wrong about the speaker's own hands, body or present deed is asked about once, and logged |
| **What comes from outside, and when** (built) | Nobody: nothing did | The **planner** writes it before the play (`Opening.events`); the **world** makes it happen when the clock reaches it (`sim/outside.py`) | It is word arriving or a thing done off stage, never what a person of the play does. Known to those it reaches; what they do about it is theirs |
| **Promises** (built but for the skipped hours) | Each line adds one; nothing ever closes one | **World** | Opened by the line that makes it; closed by the deed, or the skipped hours, that keep it or make it impossible |
| **How people are related, and who knows it** | Play file; a model's guess at the start (stored back to front); "they have only just met" for every pair | **Play file**; the **director** fills gaps once, before the play, each with who knows it | Kept with the world's other standing facts. A character is shown only what it knows |
| **What one character thinks of another** | The character, starting from "no significant interactions" | **Actor** | Starts from the relation above. Opinion only, never the record of what is so |

## Who plans at each level

| Level | Who | What it decides |
|---|---|---|
| **Play** | The play book (`sim/book_planner.py`; every word it is told is in `src/sim/book_method.md`) | Tonight's question, what is so behind it and who knows it, the confrontations, the threads and the act each opens, returns and comes to a head in, the hours of each act and when the play ends, what comes from outside and when, the things that lie about, how often a danger comes |
| | Each lead (`settle_pursuit`) | What it is privately after, from what it alone knows; again before every act |
| **Act** | The act's writer (`BookPlanner.act`), one call just before the act is played, from the book and the record of what was played | The act's scenes, each whole: cast, place, hour, kind, title, set-up, what it is to settle, each goal, the confrontations it puts and what it does for each thread |
| **Scene** | The stage manager (`Context.plan_scene`) | How the scene opens as things now stand, what each actor is told its character does not know, what the set-up brings in; and its word, to the act's writer, that a scene cannot be played |
| | The scene owner (`sim/scene.py`) | The order of the beats the actors proposed; when the scene has arrived |
| **Beat** | The actors, and the world's ruling on each deed | What is said and done, and what comes of it |

The engine asks a planner four things (`sim/planner.py`): the opening, each act, a word on why a scene is there, and an answer where a scene cannot be set. A planner is handed where the play stands (`sim/standing.py`), gathered from the records when an act is to be written and kept nowhere. `ATWAP_BOOK=<path>` plays a saved book. Still to be put right (review of 2026-12-19, `lab/review-20261219`): a scene's hour is kept only where it is two hours or more ahead; a danger can still be brought by the dice as well as by the book; the director's reading after an act is kept and read by nobody.

What a planner keeps for itself is shown in the Director's Chair (Play book) and read by nothing else.

An actor is told the story's question, what the act is about and its part in it, and what the scene is to settle, always as a question left open. It is not told the scenes to come, or another character's part.

**When a matter is put, and which way it falls, are two questions.** When is the play book's, in its threads, and the act's writer says what each scene does for each (opens, returns, head). Which way is always the characters'. What a lead is privately after has no such dates: it is asked again before every act.

**What a person keeps back is that person's.** It is in the pursuit, with what telling it would cost, and nowhere else: no scene plan says what is to be held back, and a goal says what is wanted, never what is hidden. Whether it is told is chosen as the line is said.

## Decided (Bruce, 2026-12-16)

1. **Skipped hours.** Nothing happened in them, and promises stay open; what comes from outside may fall in them. (Decided later the same day, in place of having the world rule what each person did.)
2. **No more checks.** Where something comes out wrong, the prompt, the information or the model that wrote it is put right. The world's check of a scene, the rating of promises as beats, the second look at a beat before it is played, the check of what a look shows, the check for wants a question leaves out, and the search for a stale play are gone.
3. **Gaps in relations** are filled by the director, before the play.

## When two still differ

The play goes on with the owner's account, and both are logged with what each was told (`Trace.inconsistency`; read with `tools/inconsistencies.py`). It is never put right where it shows: it means that two were asked. Code sees only what is kept as fact; prose that differs from it (a page line that shows more than its effects) needs a reading after the play.

## Order of building

1. Going out of a scene, promises, and lines (built).
2. One writer for a scene. (built)
3. What the prompts say: the rules that contradict each other, and the owner of when each matter is put (built). Still to do: fewer beats planned ahead, the repeated wants, and the several readings of how a scene and an act came out.
4. Relations.
