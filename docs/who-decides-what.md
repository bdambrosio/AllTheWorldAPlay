# Who decides what

*Approved 2026-12-16. Rows marked (built) are in the engine; the others are to come, in the order below.* It puts the model in `performance-model.md` ("everyone proposes; only the world disposes") to each thing the engine keeps.

**The rule.** Each thing has one owner and is written in one place. Everyone else reads it there. Someone who finds it wrong says so to the owner, who answers once; nobody overrules it or keeps a copy. Code may work out a consequence (a part of the day into a clock time), never a second opinion.

**The owners.** The *play file* (what the author states). The *director* (what lies behind tonight's play, settled before it opens). The *act planner* (which scenes, in what order). The *scene planner* (one scene, written just before it is played; today's stage manager). The *actors* (what a character wants, says, tries and thinks). The *world* (what is so).

| What | Who decides today | Proposed owner | The others |
|---|---|---|---|
| **A scene's hour** (built) | Was five: the plan's part of the day, its clock time, the stage manager, a limit per act, the running clock | **Act planner** | Code turns it into a time. It gives way only to the clock and to a danger on the cast |
| **Hours that are skipped** | Nobody. Planners take it that ordinary work was done; the world says nothing happened | **World**, once, when the clock jumps | Promises and plans propose. Work one person can do alone, within the world's facts and the time, becomes real and is recorded. Nothing between two people is settled |
| **Which scenes, their order, what the act is to settle** | Act planner; the stage manager may drop a scene; a rewriter may replace one | **Act planner** | The scene planner may report that a scene's matter is already settled; the act planner drops or replaces it |
| **A scene's place, cast, opening, goals and ending** | Act planner, then stage manager, then world check, each rewriting the last | **Scene planner**, from the act plan's brief | The world check lists what is not so and rewrites nothing; the scene planner puts it right, once. So a goal cannot outlive the thing it needed |
| **What people carry and what lies where, as the play opens** | Play file, director, equipping step | **Play file**; the equipping step adds only what it leaves out | The director places clues |
| **The same, once it has opened** | The world, but the page and the record can differ (the ledger "on the desk" that was "not here") | **World** | A set-up asks for a thing; it is there only if the world grants it, and then for everyone |
| **Going out of a scene** (built) | Was three: the actor's mark, the world's ruling, and a rule that held exits while beats were left | **Actor** says what it does; **world** says from that whether it is here, away until about a time, or gone | No separate mark and no hold. Code does the rest: the beats of someone away wait, and what the errand came to is ruled once, when they are back: the deed that goes out is ruled only up to the door, and one errand is one deed, whoever went along |
| **What a deed comes to** (built) | The actor wrote deed and line together, and the world ruled on both at once | **World**, on the deed, before the line is spoken | The actor says what is tried. Where it cannot be done the actor is told; in a reply, it answers once more |
| **What a line claims** (built) | The speaker; the world rewrote what the stage did not bear out (39 lines in 461) | **Actor**: a line stands as said | It is never taken for what is so. One wrong about the speaker's own hands, body or present deed is asked about once, and logged |
| **Promises** (built but for the skipped hours) | Each line adds one; nothing ever closes one | **World** | Opened by the line that makes it; closed by the deed, or the skipped hours, that keep it or make it impossible |
| **How people are related, and who knows it** | Play file; a model's guess at the start (stored back to front); "they have only just met" for every pair | **Play file**; the **director** fills gaps once, before the play, each with who knows it | Kept with the world's other standing facts. A character is shown only what it knows |
| **What one character thinks of another** | The character, starting from "no significant interactions" | **Actor** | Starts from the relation above. Opinion only, never the record of what is so |

## Who plans at each level

| Level | Who | What it decides |
|---|---|---|
| **Play** | The director (`sim/director.py`, `Context.frame_episode`) | Tonight's question, what is so behind it, the things that show it, one past for each lead, perhaps one person who knows a part, the night's style. Nothing about the order in which any of it comes out |
| | Each lead (`settle_pursuit`) | What it is privately after, from what it alone knows; again before every act |
| **Act** | `generate_act_central_narrative` | What the act is about |
| | The playwright (`Context.integrate_narratives`) | The act's scenes, one act at a time, from the pursuits and the record of what was played |
| **Scene** | The stage manager (`Context.reground_scene`), then the world's check | The scene as it opens, just before it is played |
| | The director (`survival.director_danger`) | May bring a danger upon the cast as a scene opens, according to the night's style; one an act at most |
| | The scene owner (`sim/scene.py`) | The order of the beats the actors proposed; when the scene has arrived |
| **Beat** | The actors, and the world's ruling on each deed | What is said and done, and what comes of it |

An actor is told the story's question, what the act is about and its part in it, and what the scene is to settle, always as a question left open. It is not told the scenes to come, or another character's part.

**Nobody owns the order in which the play's threads are brought in.** The number of acts is fixed at three and a closing one, and each act is written when it is reached. The opening act is told to establish the question and create tension, and every act to have a scene that turns on a request one character has reason to refuse.

## Decided (Bruce, 2026-12-16)

1. **Skipped hours.** The world may have someone do alone what they promised or plainly set out to do.
2. **The world check** lists faults and does not rewrite. The scene planner answers once; a fault still there is logged and the scene is played.
3. **Gaps in relations** are filled by the director, before the play.

## When two still differ

The play goes on with the owner's account, and both are logged with what each was told (`Trace.inconsistency`; read with `tools/inconsistencies.py`). It is never put right where it shows: it means that two were asked. Code sees only what is kept as fact; prose that differs from it (a page line that shows more than its effects) needs a reading after the play.

## Order of building

1. Going out of a scene, promises, and lines (built).
2. One writer for a scene.
3. Skipped hours, each thing done in them ruled as an ordinary deed, once, when its time has passed, as an errand is. With it, a deed done at another place on the map: someone back from there is ruled without sight of what lies there.
4. Relations.
