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
| **Going out of a scene** | The actor's mark and the world's ruling. Hu's deed was ruled "goes out of the scene", her mark said no, and the ruling was dropped (`resolver.py:422`) | **Actor** decides to go; **world** records it from the deed | No separate mark: if the deed goes out, the person has gone |
| **Promises** | Each line adds one; nothing ever closes one | **World** | Opened by the line that makes it; closed by the deed, or the skipped hours, that keep it or make it impossible |
| **How people are related, and who knows it** | Play file; a model's guess at the start (stored back to front); "they have only just met" for every pair | **Play file**; the **director** fills gaps once, before the play, each with who knows it | Kept with the world's other standing facts. A character is shown only what it knows |
| **What one character thinks of another** | The character, starting from "no significant interactions" | **Actor** | Starts from the relation above. Opinion only, never the record of what is so |

## Decided (Bruce, 2026-12-16)

1. **Skipped hours.** The world may have someone do alone what they promised or plainly set out to do.
2. **The world check** lists faults and does not rewrite. The scene planner answers once; a fault still there is logged and the scene is played.
3. **Gaps in relations** are filled by the director, before the play.

## Order of building

1. Going out of a scene, and promises: small, and skipped hours need both.
2. Skipped hours.
3. One writer for a scene.
4. Relations.

After 1 and 2, play one act of *A Better Life* and read it before going on.
