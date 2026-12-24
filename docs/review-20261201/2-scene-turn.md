# Scene and turn

Subagent report, 2026-12-01, verbatim. Read-only review of ATWAP 8bd1cd2 and ImprovStage 32972c1; a model reader's findings, not all checked.

SCENE and TURN. Read: ATWAP agh.py turn code, scene.py, run_scene / reground_scene in context.py, resolver.py (lines), record.speech, stage.py, prompt.py, simulation.py, llm_api.py; ImprovStage play.py, scene.py, prompts.py, turn.py, arch. 16-23, spec 2.6-2.8, 8, 12.5-12.6, 17.2; the latest book whole, others in part. Nothing found in SpeechStylizer for this level: lines are spoken as written.

## 1. How it works

**ATWAP scene.**
- Set-up: `reground_scene`, `scene.notes`, set-up shown, picture awaited, then `check_decision_required` (and sometimes `decide`).
- Then each character in turn (context.py:1792-1863): account update, appraise, goal, task plan, portrait.
- Then `scene.outcomes`, `scene.beats` and the beat loop. A beat's first act comes from one prompt (`generate_acts`). Replies come from a different one (`generate_dialog_turn`) until a tracker and line counts end the talk. Then the next beat's owner opens afresh.

**One reply, strictly in order:**
1. `scene.track`: Flash, effort "high"; its tag is not in MECHANICAL_TAGS or PLAN_TAGS (llm_api.py).
2. `bystander_cut_in` if three are present; a cut-in gets its own line ruling.
3. `generate_dialog_turn`.
4. `stage.resolve_say`: GLM-5.3, low. Only then is the line shown: agh.py:1376 rules, 1395 shows.
5. At a talk's end, `update_ledger` twice (agh.py:2422, 2429).
6. After a solo deed, `infer_goal` per watcher (agh.py:1498).

`scene.done` also runs twice before a beat if the scene has arrived, `scene.track` otherwise.

**Act prompt blocks.**
- Preamble.
- Director's notes: set-up, kind, objective, pre-made decision, unseen places, unknowns, "scene is not over", keeps.
- Task; goal.
- Character frame: self + Lately, drives, stance, account, situation, witnessed, people, places/things, achieved goals, 10 memories.
- Here-and-now: surroundings, whereabouts, body, stage account, clock, places, what stands, keeper offers.
- Done-so-far, about a dozen rules, a 7-field form, examples.

The reply prompt has no drives; the act prompt has no `tried` note (agh.py:2685 only).

**ImprovStage.** Each person's want is asked once, with playing notes. A turn is propose (Flash, high), then show words, then settle only if there is a deed, then the director in line. Story-reading runs behind. No beats, goals, tasks or tracker. A director's reading ends the scene. Code and calls stay two lines ahead of the reader (`AHEAD=2`).

## 2. Findings

**F1. Shown lines probably lag and arrive in bursts (code + toy simulation; not observed live).**
- Model calls are synchronous (`requests.post`) on the same event loop as the UI poller (simulation.py:821, 683: one message per pass, then `sleep(0.1)`).
- A talk yields only by `sleep(0)` (agh.py:1398, 2414), which resumes the play before the expired poller timer is served.
- An asyncio toy with 7.5 s a line: line 2 shown 7.5 s late, lines 3-5 by 15-22 s, then four lines at once at the beat's `sleep(1.0)`. With calls in a thread: no lag.
- If true, this is the largest pacing fault here and nearly free to fix. No generation timing would show it.

**F2. Bookkeeping is sequential on the turn path: confirmed.** `to_thread` covers only pictures, `told_in`, `spent` and thread writing. Spec 2.6 found no overlapping calls in three runs. X13: up to eight at once cost nothing visible.

**F3. The gap between scenes is the largest wait, and is in neither project's per-line median.** Estimated from code, last line to next first line: about 25-30 calls. Scene end: goal test per person, sheet, outcomes, told-in, `reason_over` per person, two portrait prompts. Opening: as above. Most are independent across characters.

**F4. Beats restart the talk (text observed, cause inferred).** 18 of 150 lines in lost-1129 are the same speaker twice running. Most I read are topic jumps or repeats:
- "No clue" about the scratches is followed at once by "What do you think made them, think hard."
- A watch report, then "Fuller version, then:", the report again.
- "Why east with me?" straight on her own confession, so Joe never responds to it.
- Ch. 7 asks and answers what she saw east; ch. 8 asks again.

`already_done` is a patch on this. The restart also swaps the actor's memory: drives without `tried`, or the reverse.

**F5. The bargaining voice is asked for, many times over.**
- `OUTCOMES`: "she grants it, or she refuses".
- `BEATS`: a beat for each matter: "asks, offers, presses".
- Objective note: "Bring it to a head".
- Reply rules: "raises the price, concedes"; `tried`: "harder or at a price".
- `WAYS`: "give a little to get a little"; relationship ledger "Owed between you".
- Scene craft: trust "shown by what it costs"; promises for now become beats.

Lost-1129: deal 18, ledger 12, pact 9, terms 7 in 150 lines. The same trust matter is settled in ch. 2, 3, 7, 8, 9 and 12. Bellona 22 Nov: "fair" 16, trade 12. Memory noted this voice on 15 Nov; later changes added to it. The task prompt also asks every scene to "create new conflict… misdirect crucial information", lulls included.

**F6. Scenes end on arrival, cutting the reaction.** In `natural_dialog_end`, `owner.over` is tested before `awaiting`. Lost-1129 ends the whole play on Samantha's withheld past ("it was a guy… Short version"), unanswered. Lost-1123-171920 ends on an unanswered demand; its ch. 2 and 8 end on questions. (Mechanism inferred; traces gone.)

**F7. Floors do not protect scenes.** FLOOR (11/13) delays closing only while beats remain. Lines per scene: 16,13,5,6,7,12,24,7,33,9,3,15. Ch. 11 is three lines, then "leaves for the next blaze"; ch. 12 reopens at the same trunk "an hour into the walk". With exits freed, a setting-off ends a scene that the next plan needs.

**F8. A leftover hold pulls the other way.** agh.py:3276: "Nobody sets off… does not propose going now", while beats remain. Exit holding was removed on 29 Nov; this stayed. The beats it counts are invisible to the actor. It plausibly feeds dithering (ch. 1 and 6). Guidance, so allowed, but it serves the schedule, not the person.

**F9. A choice is decided before its scene** and given as "X comes to choose…". It can rob the scene of its turn.

**F10. Wording locks in.** The reply prompt replays 40 lines of talk; "do not reuse phrases" does not hold. WP-1, ledger and dawn-ish run for five chapters. ImprovStage shows 12 entries, but openings are too short to prove that cures it.

## 3. Ideas

1. **Let the page breathe (S; ATWAP review).** Run `LLM.ask` off the loop on the turn path, or drain the queue after `to_page`. Moves pace and waiting. Risk: thread-safety of shared state; draining is safer. Test: compare `dialog_turn` with `transcript_line` times in one run.

2. **Words first (S/M; ImprovStage measured in aggregate, never alone).** Show a words-only line before `resolve_say`; run the ruling alongside the next proposal, and join before that proposal's ruling. 94 of 150 lines in lost-1129 are words only. Findings already change nothing except `aloud` stripping and word-only hand-overs (3-4 of 108, spec SPD-6). Risk: the next proposer lacks fresh tells, names or promises; names need code. Test: replay recorded lines, counting those whose ruling alters the next prompt.

3. **Behind the path, and overlapped (M; design + X13).** Behind: ledgers, `infer_goal`, `reason_over`, appraisal after the first act. Run the tracker alongside the reply and discard the reply if the talk ends. Run each character's goal, plan and portrait together. Prepare the next set-up while the last scene winds down. Risk: stale accounts; wasted replies. Test: drop `infer_goal`, or lag the ledger one talk, in paired act prompts, blind read.

4. **No beats: wants and turns (L; ImprovStage mechanism, confounded).** Goal + tasks + outcomes + beats become one want per actor ("what you want of the other, what makes it hard to ask") and 2-3 playing notes. Listener speaks next; the sheet stays only as the director's reading. Moves F4 and F5. Risk: whole plays lose event density; three people need a chooser; a supporting role's business vanishes. Test: from saved prompts, replay turns at beat boundaries with task/goal replaced by want + notes; blind-read repeats and topic jumps.

5. **Soft beats (S/M; spec D-23).** Keep the proposals as a private list of occasions in the owner's prompt. The listener answers; no beat owner takes the floor unless the talk rests (`awaiting` false). Same test; cheaper than 4.

6. **One turn prompt (M; both).** One view for opening and replying: drives, tried, own deeds, stage, talk. Cut near-empty blocks by ablation: achieved goals, 10 memories, resources, duplicated account and situation. Risk: losing a block that quietly carries character. Test: leave-one-block-out on fixed prompts on Flash, readers blind.

7. **Take the price out of the prompts (S; new).** Rewrite F5's phrases together: matters as "what changes between them", not grant/refuse; relationship ledger without "owed". Risk: directionless or coy talk; the pressing lines give drive. Test: 20 recorded replies per arm, counting bargaining vocabulary and blind preference. Replays inherit contaminated talk, so start from scene openings.

8. **A settling beat after arrival (S; ATWAP review).** Arrival stops new beats, but a talk ends only when nothing waits, and the hearer of a disclosure gets one reply. Adapt ImprovStage's "could well stop here" wording, checked by tracker. Risk: longer tails. Test: replay the tracker on recorded endings.

9. **Reader-paced buffer (M; ImprovStage built, effect unmeasured).** Release lines at reading speed, staying N ahead and idling otherwise. Hides slow turns; gives time to 3. Risk: director/viewer interventions act on a later stage; wasted lines on stop. Test: simulate on recorded timings.

10. **Delete the hold and the pre-decision (S; ATWAP review).** Remove agh.py:3273-3277 and `check_decision_required`/`decide`. Saves calls; frees choices. Risk: earlier emptying (F7), fewer shaped climaxes. Pair the hold with 11. Test: replay act prompts with and without; count leave marks.

11. **Scene follows the cast (M/L; new).** A joint exit continues as travel and arrival, not a scene end plus a re-placing; the next set-up starts from the destination, created if needed. Test: audit every "leaves with" in the books against the next set-up.

12. **Playing notes only (S; ImprovStage design, untested alone).** Add 2-3 how-to-play notes to `scene.notes`. Evidence for notes alone is nil. One V-16 leak occurred (arch. 20), so each actor's notes should come from its own view only.

**Do not port:** the light settle form (lost blind: life 3.1 against 1.9, lower is better); late director answers; the 16/36/56 line thresholds. The director's reading was exercised by one complete scene, whose stop was missed by a parsing bug.

## 4. ATWAP does better

- Three or more: cut-ins, `<to>`, tested in play.
- Deeds already restrained by prompt (56 of 150 lines, against ImprovStage's first 57 of 60).
- Form retries rare on the turn path; physical consequence carried through acts.
- Scene kinds, the idle line and keeps: ch. 9's lull is the warmest talk in the book. Do not lose it with the beats.
- Lies, names and tells handled; scenes connect across time. ImprovStage has never played an act.

## 5. Weakest claims

- F1 is a toy, not a live trace.
- F3's count is from code; caches and skips vary.
- F5 is correlation: the model's own habit may dominate, and GLM changed roles in November.
- F4's mechanism needs `scene_task` traces, now deleted; a person may speak twice by intention.
- F6 rests on book text and one branch order.
- lost-1129 ran world/scene-craft guidance off. Some craft lines in F5 were absent there, so they cannot have caused its bargaining, and the current default is unplayed.
