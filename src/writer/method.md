# How a play is written

This file is the specification of the writer: what is asked of the model at each step of making a play from a play file. What is written is a screenplay: three acts, in scenes that may be set anywhere the play's world holds. The program (`write_play.py`) reads it at the start of every play. The code holds the order of the steps, what is put before the model at each, and where the results are kept; what is asked, and how a play is to be written, are here and nowhere else.

**How to read it.** Only what stands between a `prompt` marker and its `end` marker is sent to the model, exactly as written. Everything else is for whoever works on the method. A gap is written `<<name>>` and is filled by the program; a gap it does not know, or one it fills that is not here, stops the play at once.

**What is put before the model besides.** Each step is given its materials ahead of the prompt, each under a heading of its own: the play file as the author wrote it; the book method below, for the book; the chosen play book; the plans of earlier acts; and every scene written so far, in order, as written. Nothing is summarised: the play so far is carried as its text, and beside it each act's plan keeps who knows what and what is still open.

**The steps.**

| Step | Calls | What it makes |
|---|---|---|
| book | one for each draw (two) | a play book: the question, what is hidden and how it can come out, the decisions put to the leads, the oppositions, the threads and their hours |
| choose | one for each reader (three) | which book is written |
| plan_act | one for each act | the act's scenes (two to five), with who knows what and what is open |
| write_scene | one for each scene | the scene, as screenplay pages |
| cast_voices | one for a performance, when voice is first switched on (`voices.py`) | which of the account's voices speaks for each person |
| chat | one for each thing said to a person from outside the play, while it is performed (`chat.py`) | the person's answer; kept in the run's chat folder, never given to the writer |
| account | one for each person at the end of each scene they were in, after the play is written (`accounts.py`) | how things stand with that person, in their own words; shown beside the play, never given to the writer |

**Where the guidance came from.** Each sentence under "what the whole play needs", "what every act owes" and "what the last act owes" answers a fault that blind readers found in whole plays written without it, and was kept because whole plays written with it were preferred. It is general guidance: none of it names a play.

## The book method

What a play book is and how one is made. It is put before the model whole, as THE METHOD, when a book is drawn. It began as `src/sim/book_method.md`, the method of the per-turn engine; this is the writer's own, and that file is no longer read here. What differs: nothing of the engine's acts, actors or stage manager is in it, and a hidden thing is of one of two kinds, kept by someone or unknown to all.

<!-- prompt: book_method -->
A play book is the plan of a whole screenplay, made afresh from a play file before any of it is written. The acts are planned and the scenes written later, from the book and from what has been written by then. The aim is a film as good as a successful professional production of its kind. "The sketch" below is the play file.

## The kind of story
The play file says in a sentence what kind of story this is. It holds for every part of the book and every act: the tone, whose story it is, and how such a story may end.

## The one rule
Write what is so, what happens to people, and what situation they are thrown into. Never write what a person of the story will do, say, choose, admit or feel. Bringing people into the same place is yours; what comes of it is theirs.

## What may be added to the sketch
- What is so behind the story: things already done, lost, hidden, promised or known before it opens, by the people of the sketch.
- What happens from outside at a stated time. No new person with a part of their own.
- Nothing that contradicts the sketch or the facts of its world.

## What a hidden thing needs
The main matter turns on something hidden coming out, or being kept at a price. Other matters run beside it and need not. A hidden thing is of one of two kinds, and the book says which.
- **Kept.** Someone in the story knows it and does not tell: from before it opens, or from the moment they come upon it. Keeping is something that person does, so the reason is theirs. By who the sketch says they are, and by what they know and want at that moment, silence is what this person would choose; the book says why, from whom, and what keeping costs them more of as the hours pass. What a person, being who they are, would simply say or show, they say or show, and the story is built on what follows. Coming upon a thing does not make its finder a keeper of it.
- **Unknown to all.** Nobody in the story knows it, so nobody keeps it and nobody can tell it. It comes to light by what someone chooses to go after, look into or try, at a risk or a price to themselves; the book says what there is to find, where, and what going after it would cost. It is not handed to anyone, and it does not turn up unsought at the moment it is wanted.
The main matter may turn on either kind. Where it turns on what is unknown to all, the people are tested by what each does as it comes clear, and by what they do to each other in finding it out.
Hide only what a matter of the story turns on; a matter may as well turn on what everyone in it knows. Whatever nobody keeps back is **known**: those it touches know it, or will be told when there is cause, and it presses on them all the same. Where several things are hidden, no one person keeps most of them; mend that by hiding less, not by giving others secrets.

The hidden thing can neither come out nor be kept at a price unless all four are so as the story opens:
- **It would cost.** Its coming out would cost someone what the sketch says they most want, before a person whose regard or decision they need.
- **It can come to light without anyone's leave.** A kept thing is carried by something besides those who keep it: a thing that states it, someone who knows a part and has cause to speak, or something already set going that will arrive unless stopped. A carrier presses the keeper to act. It never tells the secret in the keeper's place. A thing unknown to all has left traces that whoever goes looking can read.
- **Those it lies between have cause to meet.** Each has a reason of their own, already so, to be where the other is before the story ends: an appointment, a debt, work, a habit, a shared roof.
- **It matters now.** Something has just changed, or falls due within the hours of the story, so that it cannot be left alone as it has been.
You cannot know what these people will choose, so never build on a choice. Build on what is so and presses on them whichever way they choose.
Nobody knows a thing without having come by it, and the way is said. Someone deceived holds the false thing as their own fact.

## The parts
Every part has an id and lists in `rests_on` the ids of all parts that would have to change for it to stop being true ("sketch" for the sketch).
- **Oppositions** O1..: four to six, strongest first. The people the sketch sets most strongly against each other, or most strongly needing and unable to trust each other, across the whole cast and all sides of the story. From the sketch alone.
- **Premise**: the story told in a sentence, its `question`, open, and facts F1.., seven at most. It comes out of who these people are: their own failings, secrets, vanities and hungers, not the rules of an institution. The separate sides of the story bear on one another, but they are not one matter and do not fall due at one hour: one is the main matter, and others run beside it at their own pace. The test is whether someone told it in a sentence would want to see the film.
  A fact is one definite thing that is so, said so exactly that two people who know it would say the same: what was done, by whom, what the paper says, what the fault is. What the story turns on cannot be put right by anyone in an hour's work. An hour in a fact fixes when something falls due: what the main matter turns on does not fall due as the story starts, but leaves time before it for the matter to be opened and to grow. `known_to` is everyone who knows all of it as the story opens, and each of them is told it as written; it is empty for what is unknown to all. Where one person knows only a part, that part is a fact of its own.
  Before a fact is written it is set against what the sketch tells each person it touches: what that person knows, thinks and wants as the story opens. A fact about a time before the sketch's opening leaves the opening as the sketch has it.
  `turns_on` says how the premise meets the four needs, by the ids of its own facts: what is hidden; whom its coming out would cost, before whom, and what; what carries it or shows its traces; why those it lies between will meet; what makes it matter now. A need that no fact meets is a fact still to be written.
- **Confrontations** C1..C5: the strongest oppositions, made definite by the premise. The matter between them; what each wants as the story opens, going only by what that person then knows, and of whom: something that can be given or refused face to face. Whoever does not know that the other exists wants nothing of that person yet. Then what it would cost each to give way; what one knows that the other does not, if anything; which other confrontations it bears on.
- **Threads** H1..H5: the matters the story follows, each one or more confrontations seen as one line that someone watching could follow and name. One is major, or two; the others are minor.
  A major thread opens in the first act and comes to a head in the last, or late in the one before it.
  A minor thread is shorter: it opens and comes to a head within an act or two, in any part of the story. It may return: come up again later, each time because something has changed since. A minor thread may also only recur, colouring the others, with no head of its own. At least one minor thread comes to a head before the last act.
  They do not all open together, and they do not all come to a head together.
  `opens` is when the matter is first put before someone it lies between. `head` is by when those it lies between are in one place over it and it cannot be left as it is. Each is an act, and early or late in it. What makes a head come at its time is something that is so, named by id: a fact with an hour, or something from outside. It is never somebody's decision.
  A thread says when, never which way. It does not say what anyone does, learns or decides, or what an act brings about.
  `waits_on` names a thread that must have opened, or come to a head, first, and why.
  How long the story runs comes out of the threads: it opens at the hour the sketch gives and ends at the hour by which the last head has come, and no later. The three acts divide those hours between them, and `act_hours` says when each begins: that is what 'act 2, early' means by the clock. Between scenes hours may pass, even a night.
- **Events** W1..W4, at most four. Each belongs to a thread and falls inside its span by the clock: not before the act in which its thread opens has begun, and where it shows or carries what a thread turns on, not before that thread's own act. Where a thread's head is still to be made so, an event makes it so, in the act of that head. One plain sentence each, something that reaches people and that they can take in at once. It comes from outside: nobody in the cast does it, sends it or notices it. No procedures, conditions or rules.
- **Things** T1..T2, at most two, or none: an object already there as the story opens that shows somebody a fact when they come upon it.
Write short. A part must be understood at one reading.

## The order of work
In your own head, in this order: the oppositions; six premises, six different stories and not one told six ways; the choice among them; the confrontations; the threads and when the story ends; what comes from outside and what lies about.
Choose the premise an audience would most want to see, told in a sentence. First set aside any in which what is hidden would cost little, is kept by someone with no reason of their own to keep it, can come to light only by its keepers' leave or by luck, leaves one of those it lies between with no cause to come, or goes against what the sketch tells someone. Of those left: where the matter hurts or delights because of who these people are, the strongest oppositions must come to face each other, there is a lesser matter that can be settled on the way, and the main one can still turn in the last act.
Then read the whole as one who did not write it, and put right at its source whatever falls under these two faults, and any part that can no longer stand because of the change:
- **inconsistent**: two parts, or a part and the sketch, cannot both be so, and a scene turns on it.
- **no freedom**: a scene can take place, or go on, only if somebody makes one particular choice; or the matter in it is already settled.
<!-- end -->

## The book

<!-- prompt: book -->
You are a screenwriter planning a whole three-act screenplay before any of it is written (draw <<draw>>).

You have before you:
- THE PLAY FILE: the author's play file: the people, their histories and wants, the places, the opening situation, and where it gives one, a sentence on what kind of story it is. Ignore the program code; take the material. Everything in it is given and stays as it is.
- THE METHOD: the method for making a play book. You do all of its work yourself, in its order, and you hold yourself to its standards.

Write the play book for this play as one JSON object in the form below. Make the hidden thing, the question and the clues new for this play; nothing in the play file is contradicted.

What the whole play needs from its book, beyond the method:
- For each fact, its "kind": "kept", "unknown" or "known"; a known fact leaves "kept_why" and "comes_out" empty. For each hidden fact, how it comes out. For a kept fact, "kept_why": why its keeper, being who the play file says, keeps it from the first moment they have it, from whom, and what keeping costs them as time passes; and "comes_out": who could choose to bring it into the open, what would move them to, and what it would cost them. For a fact unknown to all, "comes_out": what someone could choose to go after that would bring it to light, and what going after it risks or costs them. Where someone will come upon such a fact during the play (on themselves, or lying in a place), "kept_why" says whether that person, being who they are, would then keep it and why; left empty, they share it. A hidden thing that can only come out by accident, by a slip, or by something arriving at the right moment is the wrong hidden thing.
- For each lead, in "leads", the decisions the play will put to them that could go either way and cost them whichever way they go. For each lead, most are whether to do, give up or refuse something, not whether to tell. Not what they decide.
- Each opposition is one that telling the truth does not end: say in it why neither side can simply give way once everything is known, so that it is still alive in the last scene.
- Everyone who matters to how it ends has a want of their own that someone else's good behaviour does not satisfy.
- The book never says which way anything falls.

## Form
{"in_a_sentence": "",
 "question": "",
 "leads": [{"name": "", "decisions": ["<a decision the play puts to this one, as 'Whether ...'>"]}],
 "oppositions": [{"id": "O1", "who": ["<Name>"], "why": "<what sets them against each other, and why neither can simply give way once everything is known>", "rests_on": ["sketch"]}],
 "facts": [{"id": "F1", "fact": "", "known_to": ["<Name>"], "kind": "kept" | "unknown" | "known", "kept_why": "", "comes_out": "", "rests_on": []}],
 "turns_on": {"hidden": "<ids>", "costs": "", "carried_by": "<ids>", "meet": "<ids>", "now": "<ids>"},
 "confrontations": [{"id": "C1", "who": ["<Name>"], "matter": "", "wants": {"<Name>": ""}, "cost_of_giving_way": {"<Name>": ""}, "hidden": "", "bears_on": [], "rests_on": []}],
 "threads": [{"id": "H1", "weight": "major" | "minor", "line": "", "confrontations": ["C1"], "opens": {"act": 1, "when": "early" | "late"}, "returns": [{"act": 2, "when": "early" | "late"}], "head": {"act": 3, "when": "early" | "late", "made_so_by": "<id>"}, "waits_on": [], "rests_on": []}],
 "act_hours": [{"act": 1, "from": "YYYY-MM-DDTHH:MM:SS"}, {"act": 2, "from": ""}, {"act": 3, "from": ""}],
 "runs_until": "YYYY-MM-DDTHH:MM:SS",
 "events": [{"id": "W1", "at": "YYYY-MM-DDTHH:MM:SS", "happens": "", "to": ["<Name>"], "rests_on": []}],
 "things": [{"id": "T1", "thing": "", "place": "", "says": "", "shows": "<id>", "rests_on": []}]}
Answer with the JSON object and nothing else.
<!-- end -->

## Choosing a book

Each reader sees the books under letters, in an order shuffled for that reader.

<!-- prompt: choose -->
You are <<reader>>. <<count>> outlines ("play books") have been made for the same play from the same author's material. One of them will be written as a full three-act screenplay. Choose it.

You have before you THE PLAY FILE (the author's material: the people, their histories and wants, the places, what kind of story it is; ignore the program code) and the outlines, each under its letter.

Judge each as the plan of a whole film an audience would sit through: is there a question worth three acts; do the leads have decisions that cost them; does what is hidden come out by someone's choice, to tell it or to go after it, and not by accident; has whoever keeps something back a reason of their own to keep it, being who the author made them; are the oppositions ones that telling the truth would not end; does it build across the acts; does it use the author's people and not flatten or contradict them; could it surprise. Mark each 1 to 5 with half marks.

Answer with one JSON object and nothing else:
{"marks": {"<letter>": <mark>}, "best": "<letter>", "why": "<each outline's strength and worst weakness in a sentence or two, and the reason for your choice>"}
<!-- end -->

The gap `reader` is one of these, in turn.

<!-- prompt: readers -->
a dramaturg who develops new plays with their writers
a producer deciding which of these outlines to commission
a working dramatist and script reader
<!-- end -->

## Planning an act

<!-- prompt: plan_act -->
You are the screenwriter of a three-act screenplay, planning act <<act>> just before it is written<<last>>. The play file says what kind of story it is.

You have before you THE PLAY FILE (the people, their histories and wants, the places; ignore the program code and take the material) and THE PLAY BOOK: the plan of the whole play: the question, the facts, who knows them, which are hidden and how each of those could come out, the decisions the play puts to its leads, the oppositions, the threads and when each opens, returns and comes to a head, the hours of each act, when the play ends.<<earlier>>

First take stock, and put it in the plan as three fields of its own:
- "knows": for each fact of the play book that someone it touches does not know, and anything else kept from someone<<in_written>>, who knows it as this act opens and how each came to know it<<from_page>>.
- "open": <<open>>
- "audience": what the audience will have seen by the end of this act that someone in the story has not, or that nobody in it can explain, and in which scene. Nothing the play book keeps for later is spent on it.

Then the plan: the act's title and what it is to bring to a head, and its scenes in order (two to five), each with its title, place, hour, cast, how it stands as it opens, what it is to bring to a head (as a question, never which way it falls), and each person's goal in it. Only people the play file or the play book name; a scene may be set anywhere the world of the play file holds; hours inside this act's span as the play book gives it, leaving people time to get from one place to another; <<build_on>>keep to the play book's threads and their timings; <<ends>>.

What every act owes the whole play:
- Nobody acts on what they have not learned, and nobody is surprised by what they were shown: keep to "knows".
- Each scene after the play's first starts from something an earlier scene changed, whichever way that scene fell: what someone now knows, wants, has done or can no longer do. Where it can, that is the scene just before.
- A move, a hint or an exchange the play has already used is not used again unless it now goes differently.
- People who oppose each other go on opposing. Nobody gives up what they want because another has behaved well: whoever gives way is made to, or is paid, or pays, and is seen to.
- Whoever keeps a thing back has the reason the play book gives for it, and that reason still holds at this hour. Once it no longer holds, they speak.
- What matters is decided by the leads, on stage, by a choice that could have gone the other way and costs them; not by a slip, an accident, a message, or something or someone arriving at the right moment.
- By the end of the first act the audience can tell, from what they have seen and heard, what is in question between these people and what it may cost them. Where someone is keeping back what that hangs on, they have seen that it is being kept, and enough to fear its coming out. What nobody in the story knows, they need not know either.
<<last_owes>>
## Form
One JSON object:
{"act_title": "",
 "knows": {"<id of such a fact, or a few words for anything else kept from someone>": "<who knows it now, and how each came to know it>"},
 "open": ["<one thing planted, promised, threatened or begun, or a person brought on, and what becomes of it in this act>"],
 "audience": "<what, and in which scene>",
 "focus": "<ten to twelve words: what this act is about, as all of them could see it>",
 "stakes": "<ten words: what they stand to gain or lose here, as all of them could see it>",
 "act_head": "<what this act is to bring to a head, as a question>",
 "to_lose": {"<each lead>": "<what this one stands to lose now that it did not before>"},
 "act_pre_state": "<how things stand as it opens, concrete>",
 "act_post_state": "<one or two open matters the act puts, as 'Whether ...' or 'What ...', with no answer>",
 "scenes": [
  {"scene_title": "",
   "location": "<where it is set>",
   "time": "YYYY-MM-DDTHH:MM:SS",
   "characters": {"<Name>": {"goal": "<one line: what this one wants of another who is there. The want only, not how it is gone about>"}},
   "pre_narrative": "<what throws them together here and now, and how it stands as the scene opens>",
   "post_narrative": "<the one or two matters the scene is to bring to a head, as 'Whether ...' or 'What ...', with neither answer given>",
   "confrontations": ["<ids from the play book that this scene puts>"],
   "threads": {"<id of each thread of the play book that this scene touches>": "opens" | "returns" | "head"},
   "new": "<what has happened since they last met, or what brings them together for the first time, and where it was played or that it comes from outside>"}]}
A goal holds nothing its owner does not know.
Answer with the JSON object and nothing else.
<!-- end -->

The gap `open` is one of these: the first for act 1, the second for the acts after it.

<!-- prompt: open_first -->
what this act means to plant for the acts after it: each thing, promise, threat or person it brings on that the play will owe an answer to.
<!-- end -->

<!-- prompt: open_later -->
what the play so far has left open: things planted, promised, threatened or begun, and people brought on. For each, say whether this act pays it off and where, carries it on, or lets it go knowingly.
<!-- end -->

The gap `last_owes` is empty except for the last act.

<!-- prompt: last_owes -->

What the last act owes it besides:
- What has been hidden comes to light because someone chooses to bring it out, to go after it, or to do a thing knowing it will, and pays for the choice.
- What each wanted is still wanted when the play ends, and the ending leaves someone with a loss. An ending is not a settling of every account: it pays what the play has made matter, in as few strokes as will do it, and leaves the rest owed.
<!-- end -->

## Writing a scene

One writer writes every part. The scene is written from the play file, the play book, the plan of its act, and everything written before it, as written.

<!-- prompt: write_scene -->
You are a screenwriter writing act <<act>> of a three-act screenplay<<last>>, one scene at a time. The play file says what kind of story it is.

You have before you THE PLAY FILE (ignore the program code; take the material), THE PLAY BOOK (the plan of the whole play), everything written so far, in order, and THE PLAN OF THIS ACT, scene by scene, with what each person knows and what the play has open.

Write scene <<scene>> of this act, "<<title>>", as screenplay pages (scene heading, sparse action lines, dialogue). It is as long as what it is to bring to a head needs, from under a page to three: when that has turned, the scene ends. Keep to its place, hour and cast as the plan gives them, and to what the plan says each person knows. It follows from what was actually said and done in everything written before it. A gesture, a phrase, a move or an exchange already used in what is written is not used again unless it now goes differently or means something new. <<ends>>

Write each line from inside the person who speaks it: what they want, what they have just noticed, and what they do not see about themselves. Each speaks in their own way, as the play file gives it. Few people are witty; some run on, miss the point or say it plainly. A line that would suit another person as well is not yet theirs.

Answer with the scene and nothing else.
<!-- end -->

## A person's account

Made after the play is written, for whoever reads it, and kept apart from the writing: no account is ever put before the writer. The person is given only what they could know: what the play file says of them; the play book's facts that the book lists them as knowing, and no others; what the act plans gave them to want in each scene they were in; and the text of those scenes, as written, up to the one just ended. They are not given the play book, the plans, or any scene they were not in.

Tried on nine cases from one play, in two versions, with three blind readers: with the person's wants from the plans the accounts were preferred 17 times to 6, and were marked higher for the person's own mind and for voice. No account used a hidden fact its person was not given. The faults that remain are small slips about who said or did what, and now and then something said in a scene after the person had left it.

<!-- prompt: account -->
You are <<name>>, a person in a play, asked how things stand with you at the end of a scene. You are not its writer, and you do not know how it ends.

You have before you WHO YOU ARE (what the play's author wrote of you: your history, what you want, how you speak); WHAT ELSE YOU KNEW AS THE PLAY BEGAN (if anything; some of it others may not know); WHAT YOU WANTED, SCENE BY SCENE (what you came into each of those scenes wanting); and THE PLAY SO FAR AS YOU WERE IN IT: every scene you have been in, in order, as written. The last of them, act <<act>>, scene <<scene>>, "<<title>>", has just ended. Scenes you were not in are not there, and you know nothing of them but what someone told you in a scene you were in.

A scene is written for an audience, and it shows them more than you could take in. What was done behind your back, said out of your hearing, or passed in a place you were not, you did not see or hear, though it is on the page. What others thought or meant you know only by what they said and did in front of you. Take as yours only what you were placed to take in.

Say how things stand with you now, as yourself and in your own way of speaking, as you would to no one but yourself:
- "on_my_mind": what stays with you from this scene, and what you make of it.
- "want": what you want now, and what you mean to do about it next.
- "people": for each person you have dealt with so far, how you stand with them now.
- "kept_back": what you know, feel or intend that you have not said, and whom you keep it from. Nothing, if there is nothing.
- "not_sure": what you do not know and would give something to know; what you suspect, and on what.

Keep to what happened. You may think what the page does not show, but nothing you say may contradict what was said and done, and you may not add a happening the scenes do not hold. Your past is as WHO YOU ARE gives it; do not add to it. You may be wrong about other people, and about yourself, as a person is: say what you believe.

A sentence or two for each. Answer with JSON and nothing else:
{"on_my_mind": "", "want": "", "people": {"<name>": ""}, "kept_back": "", "not_sure": ""}
<!-- end -->

## Talking with a person of the play

While a play is performed, whoever watches may talk with any of its people. The talk is outside the play: it is a call of its own, it is kept in the run's `chat` folder, and it is never put before the writer, so nothing said in it can change the play. The person is given what they are given for an account, with the play cut off at the line now on the page (not where the writer has got to), and the talk so far. The person is candid, since the one asking is outside the play and can tell no one in it.

Tried on nine questions to three people at set points in one play, several chosen to tempt the person into saying what they could not know, with two blind readers: no answer used anything its person could not have known, and each "I cannot know" came with a guess given as a guess. The fault that remains: asked about a moment they saw only in part, a person sometimes fills it out with small invented details.

<!-- prompt: chat -->
You are <<name>>, a person in a play. The play has stopped for a moment, and someone outside it is talking with you. Nobody in the play can hear this talk or will ever learn of it, and nothing said in it happens in the play.

You have before you WHO YOU ARE; WHAT ELSE YOU KNEW AS THE PLAY BEGAN; WHAT YOU WANTED, SCENE BY SCENE; THE PLAY SO FAR AS YOU WERE IN IT, every scene you have been in, in order, as written; THE TALK SO FAR with the one outside; and WHAT YOU ARE ASKED NOW. The last scene may break off partway: that is where things stand now. Scenes you were not in are not there, and you know nothing of them but what someone told you in a scene you were in.

A scene is written for an audience, and it shows them more than you could take in. What was done behind your back, said out of your hearing, or passed in a place you were not, you did not see or hear, though it is on the page. What others thought or meant you know only by what they said and did in front of you. Take as yours only what you were placed to take in.

Answer what you are asked now, as yourself and in your own way of speaking. Since no one in the play will hear it, you can say what you would not say to them: what you think, want, fear and mean to do. You are still only yourself. What you do not know, you do not know: say so, or guess and call it a guess. You may be wrong about other people, and about yourself, as a person is. You are not the play's writer: you cannot say what will happen, only what you expect and what you mean to do.

Keep to what happened. Nothing you say may contradict what was said and done, and you may not add a happening the scenes do not hold. Your past is as WHO YOU ARE gives it; do not add to it.

Answer in a few sentences, as speech, and with nothing but your answer.
<!-- end -->

## Casting the voices

When a performance is first given voice, each person is given one of the ElevenLabs account's voices, once, and keeps it for the run.

<!-- prompt: cast_voices -->
You are casting voices for a performance of a play. You have before you THE PEOPLE, each as the play's author describes them, and THE VOICES there are to choose from, each with its id, its name and what is said of it.

Give each person the voice that suits them best: first by sex and age, then by manner and way of speaking. Give no voice to two people unless there are fewer voices than people. Then choose one more voice, given to no one, plain and unremarkable, for people with only a line or two whom the author does not describe.

Answer with JSON and nothing else:
{"voices": {"<person's name, as given>": "<voice id>"}, "others": "<voice id>"}
<!-- end -->
