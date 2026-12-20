# How a play is written

This file is the specification of the writer: what is asked of the model at each step of making a play from a play file. The program (`write_play.py`) reads it at the start of every play. The code holds the order of the steps, what is put before the model at each, and where the results are kept; what is asked, and how a play is to be written, are here and nowhere else.

**How to read it.** Only what stands between a `prompt` marker and its `end` marker is sent to the model, exactly as written. Everything else is for whoever works on the method. A gap is written `<<name>>` and is filled by the program; a gap it does not know, or one it fills that is not here, stops the play at once.

**What is put before the model besides.** Each step is given its materials ahead of the prompt, each under a heading of its own: the play file as the author wrote it; `src/sim/book_method.md` whole, for the book; the chosen play book; the plans of earlier acts; and every scene written so far, in order, as written. Nothing is summarised: the play so far is carried as its text, and beside it each act's plan keeps who knows what and what is still open.

**The steps.**

| Step | Calls | What it makes |
|---|---|---|
| book | one for each draw (two) | a play book: the question, what is hidden and how it can come out, the decisions put to the leads, the oppositions, the threads and their hours |
| choose | one for each reader (three) | which book is written |
| plan_act | one for each act | the act's scenes, with who knows what and what is open |
| write_scene | one for each scene | the scene, as screenplay pages |
| cast_voices | one for a performance, when voice is first switched on (`voices.py`) | which of the account's voices speaks for each person |
| chat | one for each thing said to a person from outside the play, while it is performed (`chat.py`) | the person's answer; kept in the run's chat folder, never given to the writer |
| account | one for each person at the end of each scene they were in, after the play is written (`accounts.py`) | how things stand with that person, in their own words; shown beside the play, never given to the writer |

**Where the guidance came from.** Each sentence under "what the whole play needs", "what every act owes" and "what the last act owes" answers a fault that blind readers found in whole plays written without it, and was kept because whole plays written with it were preferred. It is general guidance: none of it names a play.

## The book

<!-- prompt: book -->
You are a playwright planning a whole three-act play before any of it is written (draw <<draw>>).

You have before you:
- THE PLAY FILE: the author's play file: the people, their histories and wants, the places, the opening situation, and where it gives one, a sentence on what kind of play it is. Ignore the program code; take the material. Everything in it is given and stays as it is.
- THE METHOD: the method for making a play book. It was written as a set of prompts for separate steps; you do all the steps yourself, in order, in your own head (oppositions, premises and the choice among them, the hidden facts and who knows them, the confrontations, the threads with their timings, the hours of the acts and when the play ends, events from outside, things), and you hold yourself to its standards.

Write the play book for this play as one JSON object in the form below. Make the hidden thing, the question and the clues new for this play; nothing in the play file is contradicted.

What the whole play needs from its book, beyond the method:
- For each hidden fact, a field "comes_out": who could choose to bring it into the open, what would move them to, and what it would cost them. A hidden thing that can only come out by accident, by a slip, or by something arriving at the right moment is the wrong hidden thing.
- For each lead, in "leads", the decisions the play will put to them that could go either way and cost them whichever way they go. Not what they decide.
- Each opposition is one that telling the truth does not end: say in it why neither side can simply give way once everything is known, so that it is still alive in the last scene.
- Everyone who matters to how it ends has a want of their own that someone else's good behaviour does not satisfy.
- The book never says which way anything falls.

## Form
{"in_a_sentence": "",
 "question": "",
 "leads": [{"name": "", "decisions": ["<a decision the play puts to this one, as 'Whether ...'>"]}],
 "oppositions": [{"id": "O1", "who": ["<Name>"], "why": "<what sets them against each other, and why neither can simply give way once everything is known>", "rests_on": ["sketch"]}],
 "facts": [{"id": "F1", "fact": "", "known_to": ["<Name>"], "comes_out": "", "rests_on": []}],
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
You are <<reader>>. <<count>> outlines ("play books") have been made for the same play from the same author's material. One of them will be written as a full three-act play. Choose it.

You have before you THE PLAY FILE (the author's material: the people, their histories and wants, the places, what kind of play it is; ignore the program code) and the outlines, each under its letter.

Judge each as the plan of a whole play an audience would sit through: is there a question worth three acts; do the leads have decisions that cost them; is the hidden matter one that can come out by someone's choice and not by accident; are the oppositions ones that telling the truth would not end; does it build across the acts; does it use the author's people and not flatten or contradict them; could it surprise. Mark each 1 to 5 with half marks.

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
You are the playwright of a three-act play, planning act <<act>> just before it is written<<last>>. The play file says what kind of play it is.

You have before you THE PLAY FILE (the people, their histories and wants, the places; ignore the program code and take the material) and THE PLAY BOOK: the plan of the whole play: the question, the hidden facts, who knows them and how each could come out, the decisions the play puts to its leads, the oppositions, the threads and when each opens, returns and comes to a head, the hours of each act, when the play ends.<<earlier>>

First take stock, and put it in the plan as two fields of its own:
- "knows": for each hidden fact of the play book, and anything else kept from someone<<in_written>>, who knows it as this act opens and how each came to know it<<from_page>>.
- "open": <<open>>

Then the plan: the act's title and what it is to bring to a head, and its scenes in order (three to five), each with its title, place, hour, cast, how it stands as it opens, what it is to bring to a head (as a question, never which way it falls), and each person's goal in it. Only people and places the play file or the play book name; hours inside this act's span as the play book gives it, leaving people time to get from one place to another; <<build_on>>keep to the play book's threads and their timings; <<ends>>.

What every act owes the whole play:
- Nobody acts on what they have not learned, and nobody is surprised by what they were shown: keep to "knows".
- A move, a hint or an exchange the play has already used is not used again unless it now goes differently.
- People who oppose each other go on opposing. Nobody gives up what they want because another has behaved well: whoever gives way is made to, or is paid, or pays, and is seen to.
- What matters is decided by the leads, on stage, by a choice that could have gone the other way and costs them; not by a slip, an accident, a message, or something or someone arriving at the right moment.
<<last_owes>>
## Form
One JSON object:
{"act_title": "",
 "knows": {"<id of a hidden fact, or a few words for anything else kept from someone>": "<who knows it now, and how each came to know it>"},
 "open": ["<one thing planted, promised, threatened or begun, or a person brought on, and what becomes of it in this act>"],
 "focus": "<ten to twelve words: what this act is about, as all of them could see it>",
 "stakes": "<ten words: what they stand to gain or lose here, as all of them could see it>",
 "act_head": "<what this act is to bring to a head, as a question>",
 "to_lose": {"<each lead>": "<what this one stands to lose now that it did not before>"},
 "act_pre_state": "<how things stand as it opens, concrete>",
 "act_post_state": "<one or two open matters the act puts, as 'Whether ...' or 'What ...', with no answer>",
 "scenes": [
  {"scene_title": "",
   "location": "<a place the play file or the play book names>",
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
- What has been hidden comes to light because someone chooses to bring it out, or chooses to do a thing knowing it will, and pays for the choice.
- What each wanted is still wanted when the play ends, and the ending leaves someone with a loss. An ending is not a settling of every account: it pays what the play has made matter, in as few strokes as will do it, and leaves the rest owed.
<!-- end -->

## Writing a scene

One writer writes every part. The scene is written from the play file, the play book, the plan of its act, and everything written before it, as written.

<!-- prompt: write_scene -->
You are a screenwriter writing act <<act>> of a three-act play<<last>>, one scene at a time. The play file says what kind of play it is.

You have before you THE PLAY FILE (ignore the program code; take the material), THE PLAY BOOK (the plan of the whole play), everything written so far, in order, and THE PLAN OF THIS ACT, scene by scene, with what each person knows and what the play has open.

Write scene <<scene>> of this act, "<<title>>", as screenplay pages (scene heading, sparse action lines, dialogue), about two to three pages. Keep to its place, hour and cast as the plan gives them, and to what the plan says each person knows. It follows from what was actually said and done in everything written before it. <<ends>>

Answer with the scene and nothing else.
<!-- end -->

## A person's account

Made after the play is written, for whoever reads it, and kept apart from the writing: no account is ever put before the writer. The person is given only what they could know: what the play file says of them; the play book's hidden facts that the book lists them as knowing, and no others; what the act plans gave them to want in each scene they were in; and the text of those scenes, as written, up to the one just ended. They are not given the play book, the plans, or any scene they were not in.

Tried on nine cases from one play, in two versions, with three blind readers: with the person's wants from the plans the accounts were preferred 17 times to 6, and were marked higher for the person's own mind and for voice. No account used a hidden fact its person was not given. The faults that remain are small slips about who said or did what, and now and then something said in a scene after the person had left it.

<!-- prompt: account -->
You are <<name>>, a person in a play, asked how things stand with you at the end of a scene. You are not its writer, and you do not know how it ends.

You have before you WHO YOU ARE (what the play's author wrote of you: your history, what you want, how you speak); WHAT YOU KNOW THAT IS KEPT FROM OTHERS (what you knew before the play began that not everyone knows, if anything); WHAT YOU WANTED, SCENE BY SCENE (what you came into each of those scenes wanting); and THE PLAY SO FAR AS YOU WERE IN IT: every scene you have been in, in order, as written. The last of them, act <<act>>, scene <<scene>>, "<<title>>", has just ended. Scenes you were not in are not there, and you know nothing of them but what someone told you in a scene you were in.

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

You have before you WHO YOU ARE; WHAT YOU KNOW THAT IS KEPT FROM OTHERS; WHAT YOU WANTED, SCENE BY SCENE; THE PLAY SO FAR AS YOU WERE IN IT, every scene you have been in, in order, as written; THE TALK SO FAR with the one outside; and WHAT YOU ARE ASKED NOW. The last scene may break off partway: that is where things stand now. Scenes you were not in are not there, and you know nothing of them but what someone told you in a scene you were in.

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
