# Character

Subagent report, 2026-12-01, verbatim. Read-only review of ATWAP 8bd1cd2 and ImprovStage 32972c1; a model reader's findings, not all checked.

**CHARACTER level.** Labels: [O] read in code or text, [I] inferred, [G] guessed. ATWAP paths are under src/sim/; IS = ImprovStage. Lost-29 is lost-20261129-125339.

## 1. How it works now
**ATWAP.** A character is the author's card (kept whole), a voice card, one director-written past, a ≤50-word "Lately", drives with activation, a 3-word stance, a 60-word relationship plus ledger, a per-talk `tried` note, 10 memories, a 2-hour narrative, and the director's notes. About eight separate calls feed these. Lines come from two prompts:
- `generate_acts` (agh.py:2058) opens talk from a planned task.
- `generate_dialog_turn` (2557) writes every reply.

Objectives, notes and secret-keeping are written from outside, per scene, by planner and stage manager.

**IS.** One `propose` call writes line and deed. It gets the card, past, scene-start "want of the other", lives told in the words said, own done deeds, open undertakings, the last three `turn` notes, and playing notes set once (slice/play.py:99-126). No objective, ending, drives, stance or tasks.

## 2. Findings, most important first

1. **Secrets are ordered from outside, and that beats the actor's own pressure mechanism.** [O]
   - `scene.notes` writes `#keeps` per scene from the planned ending and goals (context.py:1516).
   - The actor is told it is "not said, not hinted at and not let slip here, however the talk turns", unless that line says until what (agh.py:3282-3288).
   - The reply prompt's `tried`/cost rule says to give ground or say some of what is kept back (2652). The two pull against each other; [I] the order wins.
   - Lost-29: Samantha's history surfaces only in the play's last line, "Short version", 20 words.
   - The act-level `#keeps` is the character's own (narrativeCharacter.py:169), but it goes to the planner, not back to the actor.
   - Cause on record: without it, secrets came out in the first minute (atwap-staging-vs-quality).

2. **Change has no owner that reaches behaviour.** [O]
   - performance-model.md's proposal 3 ("How I have been changed") and the director's impetus are not built; I found neither.
   - The planner writes `#change` per person, hidden from actors (context.py:3413, 3472). So change exists only as plan.
   - "Lately" is told to keep fundamentals and not let doubt become dominant (agh.py:586-588).
   - A drive is rewritten only after 3 goals *satisfied*, and never the first drive (drives.py).
   - The one pre-scene choice (`decide`) is handed to the actor as "in the course of the scene X comes to choose: …" (3266-3269): an outcome as direction.

3. **Reflection is fed the wrong thing and speaks in the wrong voice.** [O]
   - After a scene each person runs `reason_over` (context.py:1987). Its focus is the last four *physical results* (1972), not the talk.
   - The system prompt is "You are a rational agent", and it asks for two 3-4-word "abstract solutions" to any problem (agh.py:2343-2356). Frame context does include recent lines.
   - The output becomes "your own thoughts and what you have made of things" in both line prompts.
   - [I] This pushes toward trackers and negotiators, the fault IS E.1 named ("nobody wanted anything of anybody").

4. **Machinery that does not reach the line.** [O]
   - Drives are not in the reply prompt at all. They reach replies only through stance, re-read when the card changes or a drive crosses "pressing". So they are in the act prompt and absent from answers.
   - `story_note`, act focus, stakes and `#role` reach no actor. Every `director_notes` call passes `story=False`, and the bindings at agh.py:1598-1599 and 1876-1877 have no slot in their templates. The prompt still promises "given to every actor" (context.py:3445). Removing the theme was deliberate; losing the act's matter with it looks accidental.
   - Memory abstractions surface to the actor only after their concretes are cleaned up.
   - SpeechStylizer's emotion, relationship and scene tone affect only text-to-speech.
   - Stance is three words from fixed lists, never fed by what was said.
   - `infer_goal` runs per watcher per act, to a ~6-token guess.
   - Ledger `wants` (unspoken, of the person) does reach replies. It is ATWAP's true analogue of "want of the other", but it exists only after a first talk and sits low in the prompt.

5. **Voices converge on bargaining, and the prompt speaks that language.** [O/I]
   - Crude regex count (deal, terms, pact, ledger, owe, trade, promise, price, fair…): 28% of lost-29 lines, 10-20% in the other books.
   - Both people talk in "deal", "ledger", "terms", "verdict", "honestly", "the whole pitch". In lost-29 "WP-1" occurs 16 times.
   - Reply-prompt text: "raises the price, concedes", "at a price", "count of the moves… what holding to it has cost" (2651-2652), "giving a little to get a little" (2757). The act prompt's examples are about a shared cup. The ledger keeps "owed". "Let it fall as it falls" follows "Bring it to a head" (3261).
   - Each control is sound; together they frame every talk as a transaction.
   - "Until they have given him…" in `#keeps` is a price tag by form.

6. **Own past is thin and gets restaged.** [O] One director-written sentence each. In lost-29 Joe's one trail is told three times, with the dry spring on day nine and then "day one… dry as a bone". The kitchen story is Samantha's and migrates to Joe. ATWAP already shows "you have already told X this" (record.py:217-225, paraphrased, last 12); it was in the prompt and did not hold. 8bd1cd2 fixes the promise cause, not the retelling. So IS's told-list is not a sufficient cure: arch. 18 also lists a confession made twice.

7. **The short-term account forgets.** [O] "Before this scene" covers two play-hours (consolidation.py:382, 403), so after a 7-9 h jump it covers little but the gap. Shown/seen keep 4 items. Only "Lately" and the last two wrap-ups span the play.

8. **Pauses are cut from what is heard.** [O] `\.\.\..*?\.\.\.` deletes everything between two ellipses in the line passed on (agh.py:1409, 2380). Joe and Kidd trail off by character. The full line stays in the record.

9. **Form load.** [O] The reply prompt has ~15 rules and up to six fields; `generate_acts` has ten. IS's is far shorter (V-15, I-6). But X2 measured only 1.89 vs 1.89 for declaring, so "shorter is why IS wins" is unproved.

**Corrections about IS** (slice code read):
- `mind()` computes the layered view and discards it; `WANTS` is fixed at scene start.
- Reflection is written but no later scene reads it, so per-person reflection is design only.
- Playing notes see all wants, and one leaned on an unknown fact (arch. 20).
- Life and prose gains came with wants, notes and fewer deeds together; nothing isolates any of them.

## 3. Ideas

**A. Keeping is the actor's.** Replace per-scene `#keeps` with the character's own: what I keep, from whom, why, and what it costs, updated at reflection (seeded from `act_wants`). The stage manager stops issuing orders. *Quality:* secrets leak, crack and land mid-play. *Origin:* review + spec P-30. *Risk:* the return of minute-one telling. *Size:* M. *Test:* replay recorded-shape prompts on Flash, three forms (order / own / own+cost); blind-read when and how each gives way.

**B. Want of the other, refreshed.** Before a scene, ask each actor (blind to plan) what it wants of this person and what makes it hard to ask. Put it first, above the planned objective, or instead of it. *Quality:* interest, subtext. *Origin:* IS built, not isolated. *Risk:* memory says an *inner obstacle per goal* had no effect on GLM, clear on Sonnet. *Size:* S. *Test:* paired openings, ±want, notes held off.

**C. Reflection in character.** Replace `reason_over` at scene and act end with one first-person call over the scene's *talk*: feels (and who raised it), what I make of the other, what gave way or "no change", wants, keeps. Let it write Lately, the `wants`/`stands` rows and the drive notice, replacing several calls. *Quality:* development; fewer calls. *Origin:* IS design + performance-model.md. *Risk:* models too readily say "changed", hence "no change" and a named cause. *Size:* M. *Test:* old vs new on the same scene; a reader judges which person's next line shows the scene.

**D. Planner's `#change` becomes an impetus.** The director says only what presses on this person; no "by its end… at the cost of…". The actor's own turns are read back next act. *Origin:* performance-model.md, never built. *Risk:* flatter acts. *Size:* S. *Test:* compare the scenes planned from each form.

**E. `turn`, unprompted and rare.** Add one optional private `turn` field to replies ("what moved in me and what did it; usually empty"), last three shown; drop `reason` in exchange. *Origin:* IS built; effect unmeasured. *Risk:* actors play the form. *Size:* S. *Test:* count empties; blind preference.

**F. Drain the bargain vocabulary.** Broad edit of WAYS, 2651-2652, `LEDGER['owed']`, and the `#keeps` "until" clause, to people and not trades; one non-transactional act example. *Origin:* new. *Risk:* pressure and cost go too. *Size:* S. *Test:* same recorded turns, old vs new; blind reading for voice attribution and tension.

**G. Two voice cards, one contrast.** Write cards in one call seeing the whole cast, asking for what each does with silence, humour, questions and length that the other does not. *Origin:* new (cards are written alone, SpeechStylizer.py). *Risk:* caricature. *Size:* S. *Test:* blind attribution of unlabelled lines.

**H. A small private life.** Seed each lead with 3-4 director-written particulars (a habit, a shame, a comic weakness, something half-finished) instead of one past, told lazily. *Quality:* specificity, less restaging. *Origin:* new. *Risk:* near "no canned/invented facts"; own-past generation per night is already standing practice, but **needs Bruce's ruling**. *Size:* S. *Test:* count retellings and distinct subjects over 30 lines.

**I. Story referent, not paraphrase.** Show each told story in the teller's *own words*, marked whose, over the whole performance, with claims that must not drift. *Origin:* IS measured only in part (P-7). *Risk:* length; it will not cure deafness (finding 6). *Size:* M. *Test:* re-ask lost-29's retelling turns both ways.

**J. One line-writer.** Merge `generate_acts` and `generate_dialog_turn`: same view, same words, drives in both; tasks demoted to a note. *Quality:* a person who opens and answers alike. *Origin:* IS structure. *Risk:* large; tasks currently supply momentum, and the 12 Nov removal went flat. *Size:* L. *Test:* initiating lines only, both prompts, blind.

**K. Play-long account.** Replace the 2-hour window by a first-person "what has mattered to me" of fixed length, rewritten each scene. *Origin:* review; spec P-31. *Risk:* drift and self-mythology. *Size:* S-M. *Test:* quiz the last act's actor on act one.

**L. Subtract to see.** Ablate stance and `infer_goal` together (calls saved, wait), reading for any loss. *Origin:* IS has neither. *Risk:* low. *Size:* S. *Test:* that run.

Also S, no test needed: drop the ellipsis regex after a whole-path review.

**Missing from both:** initiative (a person who brings its own business unasked); humour as a wanted quality; contradiction *within* a person played as behaviour; offers remembered (I-3, undone in IS); an audience-side sense of who these two are.

## 4. Keep in ATWAP
- The relationship ledger's `wants`/`shared`/`stands`, which grow over a play; IS's want is fixed.
- The actor's `tried` note, which IS has no analogue of (P-22 unbuilt).
- IDLE_LINE and scene kinds (lull, play): the only place charm is asked for. Bellona's harmonica and lost-29's switchback talk are such.
- "Lately" beside an untouched author's card; `own_past`; told-lists by teller and hearer; unknown names; director's sealed facts.
- The act-level `act_wants` from each character's own view, which IS has not got to.
- Third-person notes walled off from mind, and a whole play of development IS has never attempted.

## 5. Weakest claims
- That prompt vocabulary *causes* the bargaining (F): pure inference. Model habit may dominate, and card/plan goals were earlier blamed for the same thing.
- That the `#keeps` order beats `tried`: from one play plus text. The good Bellona withholding may depend on it.
- IS's advantage being character at all: 20 lines, unisolated, and its walk and pronoun faults show no long arc.
- Finding 4's dead act focus: verified by grep, but restoring it may reopen the leak that made actors play the theme ("Trap—one that fed us").
- My counts are crude regexes over differently dated, differently configured books. I read lost-29 and bellona-27 nearly whole, the others in part; laTerre, alex and others not at all.
