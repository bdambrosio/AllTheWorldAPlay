# Play, act and overall architecture

Subagent report, 2026-12-01, verbatim. Read-only review of ATWAP 8bd1cd2 and ImprovStage 32972c1; a model reader's findings, not all checked.

Paths: `C:` = /home/bruce/Downloads/AllTheWorldAPlay/src/sim/context.py. Other ATWAP files are in src/sim. "Spec" and "arch." are /home/bruce/Downloads/ImprovStage/docs/performance-spec.md and architecture.md.

# 1. How they work

**ATWAP.** The director writes a question, picks one of five-per-model answers by chance, and seals 3-4 facts, 2-3 clues, at most one mark and perhaps one knower with a need (director.py:40-148, 281-327).
- Per act (C:2847-2889): each lead's wants; an act framework (focus, stakes, roles, required scene types, `#change`); the whole act as JSON (scenes, goals, "Whether…" endings); then play; a summary; and `director.read`.
- Per scene: stage-manager rewrite, set-up and notes, pre-made choice, goal object, task plan per actor, embedding prune, outcome sheet, beats, acts.
- That is about 14 generative steps from sketch to line. The 29 Nov play took 1,198 calls (spec 2.2) for 150 lines.

**ImprovStage.** The path is question and facts → stage → each actor's want *of the other* → notes → line. A reading of the whole scene ends it, and a private reflection follows (slice/scene.py, slice/play.py). No act, thread or arc code exists. Spec 12.7 and arch. 8 are design only. One whole scene has ended on its reading (arch. 21).

# 2. Findings

**F1. First nights are never made to pay off.**
- Four acts are fixed (screenplay.py:64; C:2847). `part_unclosed` returns [] outside continued parts (C:2782), so no act is added.
- The closing act then forbids going after what is not found (C:2342), in an act whose planner is also given the leads' own wants.
- Observed, lost-20261129: the "way back" question is never answered. Joe finds his best clue (the last set of prints ran west, into the forest) *in the closing act*, where nothing may follow it.
- "Ends when ready, up to five acts" was decided 17 Nov (docs/director-design.md 2.5). It is not built.

**F2. Plays stop rather than end.** Last moments of the five complete single books:
- lost-110149: "where's your bucket?… I don't see it anywhere."
- 171920: "Let me see your boot sole".
- bellona-22: an unheeded dismissal.
- lost-1129: Samantha's past, teased all play, given as "it was a guy… Short version", and no reply.
- 152331: "No more whys from me. Promise."

Four of the five stop on something unanswered. The last is a close, but the codas leave the walking-out still to come. Nothing distinguishes the last scene. For a directed play the ending image is blanked (`'last': ''`, C frame_episode). A pending question is cut after 12 lines plus the kind's allowance, and the run ends when the beat schedule does (agh.py natural_dialog_end).

**F3. The decisive deed is hard to play.**
- Leaving or going east is agreed in acts 1, 2, 3 and 4 of 1129; from the second half of act 2 nearly everything is at the cave or the trunk a minute away. "Joe leaves with Samantha, for the next grey blaze east", then "The trunk".
- Codas elsewhere: "though nobody leaves", "nobody has left the forest yet", "do not leave the shop".
- Contributors (inferred): answers must turn on nothing beyond listed places (director.py:78), while the question may ask for a way out. While beats remain, actors are told "Nobody sets off for anywhere else yet" (agh.py:3280). A question's second half is not checked for a deed this stage can hold.

**F4. The plan's matters become record by negation.** An open matter is stated as an outcome with `happened: true` (C:2922). It then feeds the wrap-up, next planning, coda and `reason_over`. Codas read as checklists: "though no one settles whose", "her past still untold". Viewers hear the plan's unfulfilled intentions. This survives the 26-27 Nov fixes. `close_act` also makes every lead reason over the whole summary and verdict (C:3074), including scenes it was not in. The result enters its memory (agh.py `reason_over`), though C run_narrative_act says the summary "is not given to the characters".

**F5. Shape is asserted and never read.**
- `tension_points` and `#change` are traced only as records (C:1422, 3476). No later code compares them with play; `#change` text reaches only the act writer, through the framework.
- "Whether the act came nearer" is judged from the last four wrap-ups, each holding the first sentence of the last four results plus judged outcomes (C:1972, 2092), with the plan's post-state appended (C:3068, 2872). It is not read from the transcript. An unreadable reply counts as "nearer" (director.py:345).
- The one reactive device can fire only between scenes 2 and 3 of act 2 (C:2069).

**F6. The setup/payoff record is broken.**
- Threads are headed "not yet used", but nothing ever marks one used (screenplay.py:182).
- Every object anyone newly holds is a "found" thread (`consumable = set()`, C:2724), and at 12 the oldest are dropped (screenplay.py:170). Early mysteries are evicted by late apples and cups; planners are then told "Pick up at least two" (187).
- `director.told` tracks tellings, not evidence met or conclusions drawn (spec D-10).

**F7. Reversals are chosen before the scene.** `check_decision_required`, then `decide`, runs before play (C:1805-1819). The actor is told it "comes to choose X; gets there" (director_notes), beside "let it fall as it falls". This is the character's own choice, so autonomy holds. It is made without the other's lines, and a drive is marked denied before it happens.

**F8. Every play gets a mystery.** `directed=True` is the default (C:148). No file in src/plays sets it False. The design (1.7) says cafe, kittens and sage do not fit.

**F9. Plan against life.** The comparison favours fewer layers, but ImprovStage changed prompts, settling, wants and notes together. Its first form, with no notes or wants, lost every comparison (arch. 16.6: "Nobody wanted anything of anybody"). So *no direction* is bad too. The evidence implicates plan **form** (goals, beats), not direction itself.

# 3. Ideas

| Name | Change | Quality and why | Origin | Risk | Size | Cheapest disproof |
|---|---|---|---|---|---|---|
| **A. Ready, then test** | Build 2.5: a pre-test reading; loop and `kind()` (C:2832, screenplay) | Payoff, ending: test comes once enough is known | ATWAP design, unbuilt | Long plays; drifts against the "may end partly found" ruling (18 Nov), so keep to a cap of five and allow knowing non-answers | M | Read five books: would "ready" ever be true before act 4? If never, the fault is evidence, not act count |
| **B. Closing as one answered moment** | `integrate_narratives` closing branch: one scene, occasion only; drop the "stays not found" ban; end it on a whole-page "nothing waits" reading | Ending | IS design (D-33) and lightly run `READ` | Reading may never say stop; a cap is needed. JSON "true" strings (arch. 21) | S/M | GLM reading over cut-off last scenes: does it say stop where a reader would? |
| **C. Evidence and threads as referents** | Replace `add_thread`/`thread_note`: setup event, met by whom, taken up, paid or let go. Judge "used" at act end; filter belongings | Mystery, callbacks | IS design (D-10, D-27); the F6 fault is ATWAP's | Over-steers planners into clue-collecting | M; just stopping the false label is S | Hand-mark threads in two books; is one model reading level with a second reader? (X16 never run) |
| **D. Read what was played** | `director.read` and the act summary from record entries, quoted; unhappened matters not outcomes or coda; `close_act` gives a lead only what it lived | Arc, coda prose, consistency | IS principle X-2 and D-16; ATWAP review | Longer prompts; planners lose "still open", so pass it in a separate slot | S/M | Old and new coda over the books' acts; blind preference |
| **E. Rolling scenes** | Act plan = matter, pressure, who wants what; each scene written just before, from events. Merge writing with `reground_scene` | Pace, pursuit of what happened; plans overtaken cease to matter | IS design (arch. 8) | Loses act-wide build; wait between scenes unless run behind | L | Re-plan scenes 2+ from a book's actual act so far; blind comparison with the scene set-ups played |
| **F. Wants of each other** | `WANTS` also asks what is wanted *from a person* and what makes it hard to ask; re-ask at scene opening and let it replace planner goal, goal object and task plan | Character, life | IS measured only jointly (E.1 forms 1 to 2 also changed much else) | Talk-only scenes; physical business lost | S for wording, L for replacement | Recorded-style openings on Flash: goal line swapped for want, all else fixed |
| **G. Choose in the scene** | Remove `check_decision_required` and `decide`; give the occasion as a matter | Reversal, spontaneity | ATWAP review; V-16 spirit | Scenes stay deferred; denied-drive pressure lost | S | Play with ablation off and on; count real choices on the page |
| **H. Pressure with a hour** | Director writes 2-3 things already on their way (person, weather, deadline) at `behind`; code draws at act boundaries. Replaces NarrativeStaleness and its fixed menu | Rising tension, variety | ATWAP design 2.2 deck; IS arch. 8's hail | Arbitrary intrusions; must be in-world and sealed, no injury menu | M | Read decks written for five sketches: would a reader want them? |
| **I. A test this stage can hold** | `QUESTION`: the second half must be answerable by a deed here; or let the director open one reachable place (`read_place`, thread parts only today) | Ending, movement | ATWAP review | Narrows the uncanny; smaller questions | S | Score 20 generated questions by hand for a playable deed |
| **J. Kinds of play** | Author declares directed, plain or quiet; no mystery in quiet ones | Fit, warmth | IS D-36; ATWAP 1.7 | Shapeless evenings | S | Cafe once each way; blind |
| **K. Prepare behind** | Run leads' `propose_act` in parallel, coda and reading behind the next set-up | Waiting | IS arch. 2 | Stale answers | M | Time the act gap in one trace |

**Cluster worth testing first:** D, then C (the record must be true before anything reads it), then A and B. G and F-wording are independent and cheap. E is the bold inversion: plan by occasion, not scene list.

**Caution for "matters, pressures, occasions".** ATWAP already converted endings to "Whether…" (a2bd453). The result is stasis by neutral phrasing: either answer satisfies, and refusal counts as settled. Every late scene can "arrive" by refusing (bellona-22 acts 2-4). The new form needs a *pressure with a cost and an hour*, not only open matter, or it inherits this.

# 4. What ATWAP does better; leave alone

- Chance-picked sealed answers, repeat check, sealed facts, one answering fact linked to the question. ImprovStage's `begin` has no repeat check and no answering fact.
- The knower with a need and a price (`NEEDS`). It is the only existing engine of an earned reveal: spec D-32 echoes it, but the slice has no such person.
- Quoted evidence for `director.told`; thread parts with question list, strike-and-rewrite and added act.
- Whole-play scale: persistence, supporting actors, scene kinds, the "refused for good" and "someone comes wanting to give" guidance. It is strong and currently on.
- The line budget. ImprovStage found the same (D-31).
- Act-end promise clearing.

# 5. Weakest claims

- No play since 26 Nov's act rewrite was read complete except 1129, which ran with guidance off. F3 and F2 may partly improve on their own.
- "Stops unanswered" is four of five books, and I judged it myself.
- F3's cause is inferred from prompts; I have no trace. The world's finite places may be enough.
- F6 eviction is certain in code. How often it bit in performances is unknown. Planner use of the note is also unmeasured.
- F7: I did not see how often a choice was drawn in 1129, or whether actors follow it.
- E and F rest on ImprovStage openings without acts. Nothing there measures arc, reversal, mystery or ending.
- `act['act_outcomes']` and `tension_points`: I grepped src/sim for readers and found none. UI code was not searched.
