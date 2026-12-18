# Who decides what

*Approved 2026-12-16. Rows marked (built) are in the engine; the others are to come, in the order below.* It puts the model in `performance-model.md` ("everyone proposes; only the world disposes") to each thing the engine keeps.

**The rule.** Each thing has one owner and is written in one place. Everyone else reads it there. Someone who finds it wrong says so to the owner, who answers once; nobody overrules it or keeps a copy. Code may work out a consequence (a part of the day into a clock time), never a second opinion.

**The owners.** The *play file* (what the author states). The *director* (what lies behind tonight's play, settled before it opens). The *act planner* (which scenes, in what order). The *scene planner* (one scene, written just before it is played: `Context.plan_scene`). The *actors* (what a character wants, says, tries and thinks). The *world* (what is so).

| What | Who decides today | Proposed owner | The others |
|---|---|---|---|
| **A scene's hour** (built) | Was five: the plan's part of the day, its clock time, the stage manager, a limit per act, the running clock | **Act planner** | Code turns it into a time. It gives way only to the clock and to a danger on the cast |
| **Hours that are skipped** (built) | Planners took it that ordinary work was done; the world said nothing happened | **World**: nothing happened in them but food, drink and rest, and what comes from outside at its own hour | No ruling is asked. A promise made for those hours stays open, and the scene planner is told so |
| **Which scenes, their order, what the act is to settle** | Act planner; the scene planner may drop a scene; a rewriter may replace one | **Act planner** | The scene planner may report that a scene's matter is already settled; the act planner drops or replaces it |
| **A scene's place, opening, goals, ending and the actors' notes of it** (built) | Was three, each rewriting the last: act planner, stage manager, world check | **Scene planner**, from the act plan's brief | It writes by one text of what a scene may have in it (`resolver.SCENE_RULES`), and what it writes is played: nothing reads it over. `sim/scene_check.py` reads a scene against the world offline, for trying a change to the planner |
| **What a character will choose in a scene** (built) | Was two: a choice made for the character before the scene and told to its actor, and the ending, kept open | **Actor**, in the scene | Before the scene each lead in it says what it is inclined to next, to the scene planner alone. A preference, never a plan; kept nowhere but the debugging log |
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
| **Play** | The director (`sim/director.py`, `HousePlanner.settle_opening`) | Tonight's question, what is so behind it, the things that show it, one past for each lead, perhaps one person who knows a part, the night's style; and in which acts each fact and each past may be put |
| | Each lead (`settle_pursuit`) | What it is privately after, from what it alone knows; again before every act |
| **Act** | `HousePlanner.generate_act_central_narrative` | What the act is about |
| | The playwright (`HousePlanner.integrate_narratives`) | The act's scenes, one act at a time, from the pursuits and the record of what was played |
| **Scene** | The scene planner (`Context.plan_scene`), hearing each lead's leaning as of the scene's hour | The scene as it opens, just before it is played |
| | The director (`survival.director_danger`) | May bring a danger upon the cast as a scene opens, according to the night's style; one an act at most |
| | The scene owner (`sim/scene.py`) | The order of the beats the actors proposed; when the scene has arrived |
| **Beat** | The actors, and the world's ruling on each deed | What is said and done, and what comes of it |

**Who plans above the scene can be changed.** The engine asks a planner three things (`sim/planner.py`): the opening, each act, and a word on why a scene is there. The table's play and act levels are the house planner's (`sim/house_planner.py`), except each lead's pursuit, the dangers, and `director.read`, which are the engine's with any planner. A planner is handed where the play stands (`sim/standing.py`), gathered from the records when an act is to be written and kept nowhere. With the play book planner (`sim/book_planner.py`, the default; `ATWAP_PLANNER=house` for the other) the question, the facts, the things, what comes from outside and how often a danger comes are all settled in the book before the play; each act is written in one call just before it is played, from the book and the record; there is no director's person, no framework and no closing act after the third. When a matter is put is decided by what the book's planner puts in each act, and by nothing else. `ATWAP_BOOK=<path>` plays a saved book. What a play book is, and every word the model is told in writing one, are in `src/sim/book_method.md`; the planner's code holds the order of the steps and the form the engine needs.

What a planner keeps for itself is shown in the Director's Chair (Play book) and read by nothing else.

An actor is told the story's question, what the act is about and its part in it, and what the scene is to settle, always as a question left open. It is not told the scenes to come, or another character's part.

**When a matter is put, and which way it falls, are two questions.** When is the director's: as it settles the facts behind the play and each lead's past, it gives each the first act it may be put in and the act it is due by (`Screenplay.span`). The framework of an act, the playwright and the scene planner read the same list (`Screenplay.matters_note`): not yet, open, due in this act, fallen. After each act the director says which fell, from what was played (`director.read`). Which way is always the characters'. What a lead is privately after has no such dates: it is asked again before every act.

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
