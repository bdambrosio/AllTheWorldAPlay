# The viewer

Subagent report, 2026-12-01, verbatim. Read-only review of ATWAP 8bd1cd2 and ImprovStage 32972c1; a model reader's findings, not all checked.

Full viewer notes, written before I read the brief, code or docs: /tmp/claude-1000/-home-bruce-Downloads-AllTheWorldAPlay/7b81f980-cfed-4139-814f-cfc57ce79348/scratchpad/reports/audience.md

## 1. Viewer's response

I wanted to stop in all five plays, usually mid-Act Two. Line by line the talk is quick and kind. The plays fail in their middles, when I work out that nothing will be allowed to happen. People bargain over when to say or show something; when it comes, it is small.

**Damage, ranked**
1. **Empty payoffs.** Bellona-22 spends most of three acts on pages that read "blue door, humming woman, rain" on page after page. "Names keep till the crooked tree" yields "your own mouths". Lost-29's "not-boring half" is a trail he once planned; Samantha's secret is the last line: "it was a guy... Short version."
2. **Ask/refuse loops.** "Show the sole" in part three runs about eighty lines over several chapters ("Fifth time I've said it"). The sole is never shown, then the print is called "a guess". Bellona-22's tin is promised and withdrawn all play.
3. **No proportionate reaction.** Their own fresh prints run both ways: "don't do the math on it." Lanya doubles over with cramps; nobody notices. Agnes asks, "Why carry it a year?"; nobody answers.
4. **Nothing costs anybody.** Dangers are announced and pass. Agreements to leave substitute for leaving.
5. **One voice, one idiom.** Cover the names and Kidd is Lanya. Marisol, Nadia, Marta, Agnes and Walt are one clipped gatekeeper. Everybody keeps accounts ("owe", "square", "ledger", "fair warning"; forms of "count" 87 times in Bellona-22).
6. **They stop rather than end:** "where's your bucket?", "Half a name's none of my stock", before the first stitch of a button promised twenty chapters earlier.
7. **Front matter promises another play.** Bellona-27's question is the lost lover, never mentioned in 98 lines.
8. **Book.** Duplicated set-ups, "Shop2", "(4 min)" receipts, clock headings minutes apart, act summaries saying nothing was settled.
9. **Contradictions.** Only character ones hurt: Joe vows he doesn't know how he got the scratches, then knows; two people share one kitchen story.

**Best moments:** the sweater and "So I used it"; Joe shouting after promising quiet; Lanya catching him with "streets went dark"; the walking-home song in the dark; the tune in the empty shop; pencil, not charcoal; "The Good Hour"; Samantha taking Walt's arm. What they share: one person acts on another with something we already know, and the other is exposed or changed there and then. Few answer the play's question.

**By date**

| Play | Best at | Worst at |
|---|---|---|
| Bellona 22 | language | payoff |
| Lost 23 a.m. | life, forward movement | ending |
| Lost 23–25, parts | mystery opening | stalling |
| Bellona 27 | cleanest scene | Viewer intrusion, unfinished |
| Lost 29 | couple, call-backs, shaped close | least happens |

The trend is smoother and kinder but less eventful.

## 2. Likely sources

(Current code unless dated. The links from code to what I felt are inferred; the plays' prompts are gone.)

**A. Withholding is ordered, scene by scene.** `scene.notes` asks for #keeps so "the later scene that was to bring it out" has something left (context.py:1516). The actor gets "not said, not hinted at and not let slip here, however the talk turns... or says plainly that it is not for telling" (agh.py:3285-7). Agnes says exactly "Not for telling". An `until what` clause (agh.py:3286) and a no-keep when the telling is the matter now soften it. They add a price, which feeds the bargaining. Act wants also ask each lead for #keeps (narrativeCharacter.py:169).

**B. Holding on is continuously prompted.** The tracker counts "put off" or "refused and still being pressed" as unsettled (scene.py, TRACK). "Stalled" is traced and decides nothing (scene.py docstring). Every outcome gets someone who "asks for it, offers it, presses it" (scene.py:163). The actor is told "nobody sets off... does not propose going now" (agh.py:3280). Against these, SCENE_GUIDANCE says a confrontation never ends put off, and no scene is made only of guarding (stage.py:54-66). ImprovStage found the same: only a line budget held circling (spec D-31).

**C. The debt idiom is prompted.** "What holding to it has cost" and "raises the price" (agh.py:2651-2); each lead's "ready to do or give" (narrativeCharacter.py:168); the director's person always "needs" something for which they "would part with" a piece (director.py NEEDS); "Owed" and "Promised" blocks in the actor prompt. Each is sensible alone; together they give every relation one shape.

**D. The line prompt asks for a move, not a reception.** Every line "does one thing... and leaves the other actor something to answer" (agh.py, generate_dialog_turn system prompt). It can be 12-30 words, 40 in a lull or confession (stage.py:494-523), and the planner chooses the kind beforehand. I found no prompt line saying a thing may land. A sweater story is answered in one line with "those prints are still sharp-edged". "Says a guess as a guess" (agh.py:2649) feeds hedging, though only as form.

**E. Secrets are one sentence deep.** Director `#past` is "one plain sentence" (director.py:132) and the pages' words "one or two plain sentences". Bellona's notebook is given as an item. ImprovStage likewise leaves written text unsettled until read out (arch. 19).

**F. Closing act.** It forbids new conflict and any return to what was not found (context.py:2336-2345). I found no rule that the last offered line is answered, or that a promised deed is done. ImprovStage D-33 has the first, unbuilt at act level.

**G. Presentation faults seen in code.** book.py:100 drops the repeated set-up only if it equals the raw one; the page copy has been through `stage.plain`, so it survives whenever cleaning changed a word. stage.py:612 (removing a doubled "the") turned "the walk the pact promised" into "the walk pact promised". The chapter opening is printed raw, hence "Shop2". The page is one growing string (App.js:104-107), with no reading-pace control that I found.

**Challenge to arch. 18.** ImprovStage's win is measured on 20-line openings. ATWAP's openings are among what I liked; my damage is all after line 60 (payoff, loops, endings). "Ranks above on life and prose" says little about it; ImprovStage has not played an act either. Its "breaks level" also matters less to me than expected: geography I forgave; whose story it is I did not.

## 3. Ideas

1. **Hold a subject, not a ban.** Replace the #keeps text in the actor's prompt with a layer-5 note as in ImprovStage ("a subject of their own they would rather not come to"); drop "however the talk turns" and "not for telling". Files: context.py scene.notes, agh.py:3282. Moves: payoffs, loops, autonomy. Origin: ImprovStage design. Risk: secrets out in line four, the stated reason for #keeps. S. Test: 20 fresh scene openings to 25 lines each way on Flash, read for when told and how well. *Wrong if told by line 6 with nothing after.*
2. **Refusal as event.** When a matter has been asked and refused once on purpose, treat it as fallen and wind that matter; the next beat starts from "she has refused". Use "stalled" to stop offering new beats, not to rewrite lines. Files: scene.py TRACK/winding. Moves: loops, pace. Origin: ATWAP review plus D-31. Risk: "stalled" was judged unreliable; scenes cut early. M. Test: rerun the tracker on the dialogue of this thread's chapters 5-10; check where it would have wound against my reading.
3. **Take the ledger out of the actor.** Remove "raises the price", "cost", Owed/Promised and #means one at a time. Moves: voice. Origin: new. Risk: forgotten promises. S. Test: 20 recorded-style turns, readers count bargaining and guess the speaker with names covered. *Wrong if identification does not rise.*
4. **Landing turns.** One line of general guidance: what has just been told or found may be taken in before anything is asked; a short or wordless answer is a full turn. Follow the kind of what was *said*, not only the scene's planned kind. Files: agh.py. Moves: reaction, proportion. Origin: new, from the sweater and the note. Risk: wallowing, therapist lines. S. Test: 15 turns after a confession or uncanny find, A/B blind.
5. **Deepen before opening.** The director settles little, but what it makes withholdable must hold up: the actor privately writes its character's own past as a remembered scene (place, object, words said, cost), and a written clue gets its pages' texts with a difference between them. Moves: payoff. Origin: new; D-12 limits it. *Near the rulings on pre-scripting and the open past; leads write only their own.* Risk: recitation, as with Lanya's fog (agh.py comment). M. Test: ten secrets with and without, told once to a listener; which is worth ten chapters?
6. **Make one thing irreversible per act.** Director's levers only: lapse, arrival, loss of light, a person going (D-29). An occasion that cannot come again, never an outcome. Moves: cost. Origin: ImprovStage design/new. Risk: contrivance, spectacle. M. Test: plan 10 acts both ways; a blind reader says which they would keep reading.
7. **Cut on the turn, skip the walk.** Allow scenes to open late and lapse freely; tell the missing part where it mattered (Lost-29's nine hours were the story). Files: stage.py SCENE_GUIDANCE ("Move the play on at most once within an act"). Moves: pace. Origin: ATWAP review. Risk: unowned events in the lapse. M. Test: re-plan Lost-29's acts under both.
8. **End on an answer.** The closing note lists what is promised and unpaid (button, half apple, name), gathered at close of each act; the play stops on a reply or deed. File: context.py closing directives; Screenplay.threads. Origin: D-27/D-33. Risk: tidy endings, quota play. S/M. Test: five transcripts cut two pages before the end, ten closing plans each.
9. **Contrast in casting.** Show the director, writing `#person`, the manner of earlier persons *in this performance*, and give it a way of speaking besides wants and needs. Across nights: only `history`, which already exists; *check against no-memory-across-performances*. Moves: third voices. Origin: new. S. Risk: quirks. Test: 20 #person replies; readers cluster them blind.
10. **Presentation pass, no model calls.** Compare cleaned set-ups; clean at the trace; set walks, minutes and exits as prose or drop them in the book; narrate the deed *after* the line unless it causes it (ImprovStage "words before deeds"); "What it came to" optional, kept out of the book by default; replace first-person ads with looks. Moves: reading. Origin: ImprovStage measured (order, partly)/ATWAP review. S. Test: reset this book's text; ask one reader of each.
11. **Page as reader of events at reading speed**, with scrollback, interview beside the play (nothing kept), and Director's eye off. Move the Viewer out of the stage: Lanya's answer was good, but "Viewer" became a character in a set-up. Files: webworld, simulation.py:503. Origin: ImprovStage ui.md, built. Risk: staging work displacing character work (ruling). L. Test: hide Viewer lines from the record alone (S) first.
12. **Pictures at moments, not openings.** Offer one at an event the act record names as changed (the arm taken, the sewn button), without captions retelling. File: context.py picture throttle (60 s). Origin: new. Risk: spoilers, wrong hands. S. Test: regenerate four of a book's pictures.

## 4. Do better; keep

Titles; multi-act call-backs (naming game, button); third parties who want something; hidden facts with someone who knows a part; persistent objects; songs used as deeds; "play" and "lull" scenes; honest colophon; the no-refusal and no-confrontation-first choices. ImprovStage's two-hander openings should not lead ATWAP to drop third persons: Walt's arm and Marta's shirt needed them. Don't chase contradiction counts at the price of wilful acts. Joe's shout was a broken promise.

## 5. Weakest claims

- One model reader; pictures and layout not seen (text only), so idea 12 is thin.
- Causes are read from today's prompts, while the plays are 22-29 November; #keeps, exits, needs and planning changed between. Lost-29's smoothness may come from those changes (or guidance off), not from date.
- That the debt idiom comes from prompts and not from GLM's habit is guessed; idea 3 tests it.
- I cannot see whether `#past` or director facts held the empty payoffs; "one sentence deep" is inferred from format.
- Idea 2's value depends on a "stalled" reading that ATWAP and ImprovStage both found unreliable.
- My line and chapter counts are approximate; word counts (for example "count") include metaphorical and literal uses.
- Not looked at: TTS, waiting times during a live performance, Director's chair in use.
