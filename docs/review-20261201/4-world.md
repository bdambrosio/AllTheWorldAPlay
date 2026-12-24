# World, stage and record

Subagent report, 2026-12-01, verbatim. Read-only review of ATWAP 8bd1cd2 and ImprovStage 32972c1; a model reader's findings, not all checked.

**WORLD, STAGE, RECORD.** Paths are under src/sim unless stated. [O] observed in code or text, [I] inferred, [G] guessed. I ran one regex of ATWAP's on one string, and no models.

## 1. How it works now

**ATWAP.** One resolver call per deed or line sees the whole stage, the sealed facts ("What stands") and the last 14–16 witnessed entries. It returns effects and a page. Code checks that names bind, draws chance, and applies (resolver.py:296-391, 636ff). The set-up path is now sound: the stage manager gives entries, code admits them, and prose is written from the resulting stage (context.py:1419-1605). So "prose becomes state" is closed for deeds and set-ups.

What remains is about nine stores:
- the ledger (things, marks, states, absents, standing, told, promised)
- record_entries
- screenplay (facts, clues, and threads filled by a second reader of talk, context.py:2717-2736)
- scene and direction (goal, unknown, keeps)
- positions
- keeper models
- scene and act wrap-ups and outcomes
- actor memories and pair accounts
- the notes on current_state

Pairs that can disagree in principle: ledger.told and screenplay.threads (two extractors of one thing); pair accounts and ledger; wrap-ups and record.

**ImprovStage.** One append-only history, with state by replay, write permission by role, closure at a grain, and traces that must hold a cause.

## 2. Findings, viewer first

1. **What a close look shows is not kept.** [O] "A look… changes nothing that lasts" (resolver.py:67). States and marks are cut at 60 characters (survival.py `_said`, `_handle`), and a thing has one state, rewritten each time. The ruler otherwise sees only the last 14 entries. This is the condition ImprovStage's first form failed on (arch. 16.1: "nearly all the breaks of run 2"). In lost-1129, detail lives in lines and pages: "two widths, maybe three", "one coming back", "two westbound", "same boots".

2. **Walks to unlisted places go nowhere.** [O] `stage.leave` (163-198) moves nobody. `scene_spot` then resolves the exit's words, finds no such place, and returns the old position. Land.resolve knows only named places, kinds and grounds.
   - lost-1129 act 4: they leave 06:15 "for the next grey blaze". At 07:30 the set-up has them at the same trunk "an hour into the walk".
   - Act 1: "the trail east along the water" becomes the cave.
   - The resolver can make places (line 73), but this path does not need one to be made.
   - This is the largest visible slip in the latest book. It also robs the final act of arrival.

3. **Guess laundering through evidence.** [O] Ch. 5: Joe asks whether someone pacing explains "us waking here". Ch. 10's set-up has prints waiting "to be read against their own boot soles". The deed finds that they match. Spec B.4 records an 80% draw. [I] Guess to set-up to draw to answer. ImprovStage measured the condition (arch. 23): shown talk beside facts, a model makes guesses true 5 of 93 times against 2 of 94, and plants what a look ruled out 5 against 2. These are small counts, but ATWAP's resolver always gets facts and talk together. Guidance ON (now the default) should reduce this by ruling unlisted traces absent. [I] The cost would be a barren world outside two or three clues. The third state, "ask the director", does not exist in ATWAP.

4. **Evidence without cause.** [O] Director clues trace facts (director.BEHIND). Set-up `#thing` and resolver `new` and chance need no cause. Marks have a doer.

5. **Unlived time.** [O] `pass_offstage` is empty (survival.py:292). `move_on` tells everyone only "About N hours have passed". Nine hours become "reading the blazed trail". Joe's last watch was not lived, yet is cited as testimony. Samantha claims 20 out and 20 back in a 30-minute gap.

6. **Page defects that look like world faults, cheap and probably more noticed than purity:**
   - (a) `stage.plain` line 612 deletes a legitimate "the": "the walk the pact" becomes "walk pact" (I ran it). The altered copy then no longer equals the set-up, so the book prints the set-up twice (lost ch. 12; tools/book.py:100). Bellona ch. 2 prints twice the same way, "Cafe1" and "the cafe".
   - (b) The set-up is queued before the arrival walk (context.py:1764, 1775), although the prompt says the walk "is told before it". So "at the trunk…" precedes "walk to the trunk" (lost chs. 5, 10; La Terre not checked).
   - (c) Context.look's prompt asks for "{name} learns that…" (context.py:1038), and the books print it: "Joe learns that… Samantha is awake and waiting".
   - (d) 20 m trips printed as "walks to Joe (1 min)", with paired exit lines.
   
   All four sites are in current code.

7. **Possession held up in lost-1129.** [O] The bottle and cup came from nothing (guidance off). "Her jacket" is the main slip. ImprovStage's worst family, things in hand, is better in ATWAP.

**Purity with little viewer value:** ten kernel invariants, 60-character names, loose_writes counts, replay equality.

## 3. Ideas

1. **Findings kept on the thing** (resolver.py form, record.of, survival). Add a `shows` effect: what a close look revealed, with viewer list, kept per thing and given to every later ruling, set-up and those who saw it. Separate from `state`; no 60-character cut. *Moves:* world consistency, mystery pay-off. *Origin:* ImprovStage measured (arch. 16 to 18, confounded with other changes). *Risk:* longer prompts; trackers examine more; a wrong finding sticks. S–M. *Test:* build 20 two-look cases on GLM-5.3-Flash, look again 20 entries later, with and without; count contradictions.

2. **Going somewhere real** (agh exit, resolver `place`, scene_spot). When a departure names an unlisted destination, the same resolver answer gives the `place` effect (beside where, metres), and leavers are positioned there. An unresolved exit is an open journey that the next stage manager must land at a new place. *Moves:* arc, world. *Origin:* ATWAP review. *Risk:* place sprawl; ImprovStage's invented places with no hearing between them (arch. 21) and no-way-back crashes (19). M. *Test:* replay the exits printed in the seven books ("for the low way south", "next grey blaze") through resolver plus scene_spot; count those landed. Two are known to fail now.

3. **Ask the director in line** (resolver `open` effect; director.py `seal`). When a deed turns on a trace or a thing bearing on the question that is not listed, the attempt is shown and GLM-5.3 answers from stage and facts **without talk**, sealing a cause first. This replaces chance and flat absence for evidence only. *Moves:* mystery, interest. *Origin:* ImprovStage measured: 4.0 s median, in line shows 9/9 answers against 6/13; talk-free fewer faults (29/94 against 37/95). *Risk:* 31% of answers still carry a fault; triggers over-broad; coyness; no quality gain shown in play. M. *Test:* about 30 search deeds made from book scenes: guidance-on ruling against seal, blind for "fits, interesting, contradiction".

4. **Split facts from talk in evidence rulings** (record.of, `_ask`). Cheaper than 3: the deed ruler gets deeds and pages but not speculative lines, keeping the doer's words of this turn and offers. *Moves:* consistency, earned discoveries. *Origin:* ImprovStage measured for seal only. *Risk:* hand-overs and consent live in talk; the going-along test needed the others' lines (arch. 21). S. *Test:* paired search cases with a planted false guess: rate made true. Ruling consent and offers on 20 other deeds must not fall.

5. **Lived intervals** (context.move_on). For gaps over, say, 1 h each lead's actor gives one or two sentences of what it did, felt and kept, with its own view only. Effects are ruled, promises due are raised, and the stage manager opens from it. *Moves:* character development, pace, aftermath. *Origin:* ImprovStage design only (X7 unrun). *Risk:* dull; off-stage big events; undercuts the next scene. M. *Test:* write accounts for four book gaps; blind preference on the scene opening with and without.

6. **Fix the page seams** (stage.plain:612, context.py:1764/1775, Context.look's prompt, book.py). Review each broadly first. *Moves:* prose, trust. *Origin:* ATWAP review. *Risk:* 612 was for "the dense the thicket"; "learns" feeds memory, so separate shown from known. S. *Test:* plain() over the seven book texts before and after; count new ugliness.

7. **Shadow recorder** (new offline tool). Write ledger events, entries and positions as ImprovStage events and run `verify.py` after the play. No play change. *Moves:* nothing directly; it tells which slips are structural. *Origin:* kernel design plus new. *Risk:* bookkeeping absorbs attention; map coordinates and free-text states do not translate. M. *Test:* hand-translate one scene; if fewer than 3 real viewer-visible breaks show, stop.

8. **One told-store.** Replace record_threads' `told` call by ledger.told plus the lines as said, each bound to its teller; feed planners, digest and actor view from it. *Moves:* consistency of past, fewer calls. *Origin:* ImprovStage measured: the actor declares few but true tells (92% right) and extraction finds more but worse (62%). *Risk:* lost threads. S. *Test:* compare both lists on the lost-1129 text.

9. **Closure at a grain** (ruling.absent). Absents are per item, so "searched the shelf: no cans" does not cover "no tins of milk". Add "looked over: sight/search" to a place, reopened when left unwatched. *Moves:* fairness of search. *Origin:* ImprovStage (0 of 8 and 0 of 8 absent taken as there, in the form with closure and small questions). *Risk:* shuts improvisation. S–M. *Test:* 16 held-out repeat searches.

10. **Invert: places bring scenes** (new; world, reground_scene). Let the stage manager, at act start, bring one or two unexplored places with one live prospect each beyond walking sight, as places and not plots, so an act has geography to spend. All of lost-1129 sits at five spots. *Moves:* pace, arc. *Risk:* scenery over people; it must stay within "not pre-scripted". S. *Test:* plan an act from the same state with and without; blind arc preference.

11. **Whole-engine graft** (ATWAP acts over the ImprovStage kernel). Listed, not advised. The kernel has no metres, parting, third person, or acts measured. L. *Wrong if:* a three-person scene with a walk needs more than trivial kernel change; one evening shows it.

**Do not copy:**
- light settle: 35 telling breaks against 10
- safe-default wording ("begins to Hold")
- background director answers (dropped 16–21 of 47)
- speed-driven low-effort settling (3.4 mean place against 2.0)
- "with" forms before consent is shown: ATWAP's `goes_along` asks the actor, which beats the settler judging it
- prose-shaped "changes" whose unknown lines are skipped silently
- tags declared before words for `brings` (39% right)

## 4. What ATWAP does better

- Metric land, sight, earshot and walking times (ImprovStage had to add hearing and still breaks on it).
- Asking each person whether it comes.
- Entries before set-up prose, with clues tied to facts and written words kept from the start. In ImprovStage, text is invented as it is read.
- A page with if_so/not endings.
- Rulings that see whose doing each trace is.
- A try-page for every deed.
- Breaks: its openings have fewer than, or about the same as, ImprovStage's.
- It has played whole four-act performances; ImprovStage's evidence is 20-line rooms.

## 5. Weakest claims

- Findings 1 and 3 rest mostly on one guidance-OFF book; their rate under the current default is unknown.
- Arch. 23's counts are small, on one caller; extending them to ATWAP's resolver is inference.
- The "barren world" under guidance ON is inferred from prompt text.
- That viewers notice 6a–d more than evidence faults is a guess; my only evidence is reading.
- Nine stores is my count; the boundaries are a choice.
- Not checked: pictures against state, remote and radio scenes, survival.land transport, La Terre and Alex. I read only the latest lost and the 27 Nov Bellona in full; the other books by search. In ImprovStage I did not read tests/ or turn/derived/verify in full, and spec 5, 6, 8, 11 and 14 only by heading and extract; Appendix A–B were read.
