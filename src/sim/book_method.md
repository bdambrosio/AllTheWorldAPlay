# How a play book is written

This file is the specification of a play book and the guidance for filling one in from a play's sketch. The planner (`book_planner.py`) reads it at the start of every play. The code holds the order of the steps, what is put into the gaps, and the form the engine needs; what a play book is and how to write it are here and nowhere else.

**How to read it.** Only what stands between a `prompt` marker and its `end` marker is sent to the model, exactly as written. Everything else, this page included, is for whoever works on the method. A gap is written `<<name>>` and is filled by the planner; a gap it does not know, or one it fills that is not here, stops the play at once.

**What is elsewhere.** What the engine takes from any planner: `planner.py`. Who decides what: `docs/who-decides-what.md`. How good a book is gets judged by a brief kept apart from this file, so that the one is never changed to suit the other.

## The parts of a book, and who reads each

| Part | What it is for | Who reads it once the book is written |
|---|---|---|
| in a sentence | the play as someone would tell it | the writer of each act |
| question | what the whole play puts | every actor, the page, the writer of each act |
| oppositions O | who is set against whom, from the sketch alone | the writer of each act |
| facts F | what is so before it opens | the world, and each person who knows it; the writer of each act, from the record of what was played |
| confrontations C | the oppositions made definite tonight | the writer of each act: all of it. The planner of a scene: the matter and what giving way would cost |
| threads H, when each act begins and when the play ends | which matters are followed, how much each weighs, and when each is opened, returns and comes to a head | the writer of each act. The planner of a scene, and whoever writes its outcomes and arranges its beats: what the scene does for each thread it touches, as the act's writer gave it |
| events W | what comes from outside, and when | the world, which makes them happen; the writer of each act, from the record |
| things T | objects that show a fact | the world, which places them; the writer of each act, from the record |
| `rests_on` | which parts fall if this one changes | the check and the redo only |

A part that nobody reads is taken out.

## The method

Sent first in every step of writing the book (not with an act).

<!-- prompt: method -->
You are writing the play book of an improvised play, made afresh from a sketch before each performance. Scenes are planned and parts are acted by others, later, from what was really played. The aim is a performance as good as a successful professional production of its kind.

## The kind of play
<<kind>>
This is the play file's, and holds for every part of the book and every act: the tone, whose play it is, and how such a play may end.

## The one rule
Write what is so, what happens to people, and what situation they are thrown into. Never write what a person of the play will do, say, choose, admit or feel on stage. Bringing people into the same room is yours; what comes of it is theirs.

## What may be added to the sketch
- What is so behind the play: things already done, lost, hidden, promised or known before it opens, by the people of the sketch.
- What happens from outside the stage at a stated time. No new person who would have to come on stage.
- Nothing that contradicts the sketch or the facts of its world.

## What a hidden thing needs
The main matter of a play turns on something hidden coming out, or being kept at a price. Other matters run beside it and need not. The hidden thing can do neither unless all four are so as the play opens:
- **It would cost.** Its coming out would cost someone on stage what the sketch says they most want, before a person whose regard or decision they need.
- **It can travel without its keeper's leave.** Besides those who keep it, something carries it: a thing that states it, someone who knows a part and has cause to speak, or something already set going that will arrive unless stopped. A carrier presses the keeper to act. It never tells the secret in the keeper's place.
- **Those it lies between have cause to meet.** Each has a reason of their own, already so, to be where the other is before the play ends: an appointment, a debt, work, a habit, a shared roof.
- **It matters now.** Something has just changed, or falls due within the hours of the play, so that it cannot be left alone as it has been.
You cannot know what these people will choose, so never build on a choice. Build on what is so and presses on them whichever way they choose.
Nobody knows a thing without having come by it, and the way is said. Someone deceived holds the false thing as their own fact.

## The parts
Every part has an id and lists in `rests_on` the ids of all parts that would have to change for it to stop being true ("sketch" for the sketch).
- **Oppositions** O1..: the people the sketch sets most strongly against each other, or most strongly needing and unable to trust each other, across the whole cast and all sides of the story. From the sketch alone.
- **Premise**: the play told in a sentence, its `question`, open, and facts F1..F7. It comes out of who these people are: their own failings, secrets, vanities and hungers, not the rules of an institution. The separate sides of the story bear on one another, but they are not one matter and do not fall due at one hour: one is the main matter, and others run beside it at their own pace. The test is whether someone told it in a sentence would want to see the play.
  A fact is one definite thing that is so, said so exactly that two people who know it would say the same: what was done, by whom, what the paper says, what the fault is. What the play turns on cannot be put right by anyone in an hour's work. An hour in a fact fixes when something falls due: what the main matter turns on does not fall due as the play starts, but leaves time before it for the matter to be opened and to grow. `known_to` is everyone who knows all of it as the play opens, and each of them is told it as written: what somebody does not know is never written as a fact, and where one person knows only a part, that part is a fact of its own.
  Before a fact is written it is set against what the sketch tells each person it touches: what that person knows, thinks and wants as the play opens. A fact about a time before the sketch's opening leaves the opening as the sketch has it.
  `turns_on` says how the premise meets the four needs, by the ids of its own facts: what is hidden; whom its coming out would cost, before whom, and what; what carries it; why those it lies between will meet; what makes it matter now. A need that no fact meets is a fact still to be written.
- **Confrontations** C1..C5: the strongest oppositions, made definite by the premise. The matter between them; what each wants as the play opens, going only by what that person then knows, and of whom: something that can be given or refused face to face. Whoever does not know that the other exists wants nothing of that person yet. Then what it would cost each to give way; what one knows that the other does not; which other confrontations it bears on.
- **Threads** H1..H5: the matters the play follows, each one or more confrontations seen as one line that someone watching could follow and name. One is major, or two; the others are minor.
  A major thread opens in the first act and comes to a head in the last, or late in the one before it.
  A minor thread is shorter: it opens and comes to a head within an act or two, in any part of the play. It may return: come up again later, each time because something has changed since. A minor thread may also only recur, colouring the others, with no head of its own. At least one minor thread comes to a head before the last act.
  They do not all open together, and they do not all come to a head together.
  `opens` is when the matter is first put before someone it lies between. `head` is by when those it lies between are in one place over it and it cannot be left as it is. Each is an act, and early or late in it. What makes a head come at its time is something that is so, named by id: a fact with an hour, or something from outside. It is never somebody's decision.
  A thread says when, never which way. It does not say what anyone does, learns or decides, or what an act brings about.
  `waits_on` names a thread that must have opened, or come to a head, first, and why.
  How long the play runs comes out of the threads: it ends at the hour by which the last head has come, and no later. The acts divide those hours between them, and `act_hours` says when each begins: that is what 'act 2, early' means by the clock.
- **Events** W1..W4, at most four. Each belongs to a thread and falls inside its span by the clock: not before the act in which its thread opens has begun, and where it shows or carries what a thread turns on, not before that thread's own act. Where a thread's head is still to be made so, an event makes it so, in the act of that head. One plain sentence each, something that reaches people and that they can take in at once. It comes from outside the stage: nobody in the cast does it, sends it or notices it. No procedures, conditions or rules.
- **Things** T1..T2, at most two, or none: an object already there as the play opens that shows somebody a fact when they come upon it.
Write short. A part must be understood at one reading.

## Grounds for rejection
Only a fault that would stop a scene from being played:
- **inconsistent**: two named parts, or a part and the sketch, cannot both be so, and a scene turns on it.
- **no freedom**: a scene can take place, or go on, only if somebody makes one particular choice; or the matter in it is already settled.
A way for a hidden thing to reach someone takes no choice from anyone and is not a fault. Loose wording, small matters of timing, and whether it is good are not grounds.
<!-- end -->

## The steps

In this order. Each is one call, and is given the method, the sketch, the book so far and the task below. The line of JSON shows the form of the answer.

### 1. Oppositions
<!-- prompt: oppositions -->
Write the oppositions, four to six, strongest first.
{"oppositions":[{"id":"O1","who":[],"why":"","rests_on":["ids, or sketch"]}]}
<!-- end -->

### 2. Premises
<!-- prompt: premises -->
Write six premises for tonight, six different plays and not one told six ways.
{"premises":[{"n":1,"in_a_sentence":"","question":"","facts":[{"id":"F1","fact":"","known_to":[],"rests_on":["ids, or sketch"]}],"turns_on":{"hidden":"F..","costs":"whom, before whom, what","carried_by":"F..","meet":"F..","now":"F.."}}]}
<!-- end -->

### 3. Choosing one
<!-- prompt: choose -->
<premises>
<<premises>>
</premises>
Choose the one an audience would most want to see, told in a sentence. First set aside any in which what is hidden would cost little, is carried by nobody but its keepers, leaves one of those it lies between with no cause to come, or goes against what the sketch tells someone. Of those left: where the matter hurts or delights because of who these people are, the strongest oppositions must come to face each other, there is a lesser matter that can be settled on the way, and the main one can still turn in the last act.
{"first":1,"why":""}
<!-- end -->

### 4. Confrontations
<!-- prompt: confront -->
Write the confrontations.
{"confrontations":[{"id":"C1","who":[],"matter":"","wants":{"name":"what, of whom, by what this one knows"},"cost_of_giving_way":{"name":""},"hidden":"who knows what the other does not","bears_on":["C2: how"],"rests_on":["ids, or sketch"]}]}
<!-- end -->

### 5. Threads
<!-- prompt: threads -->
Write the threads, and say when the play ends. It has <<acts>> acts and opens on <<opens>>. An act is three to five scenes of ten to thirty minutes each; between scenes hours may pass, even a night.
{"runs_until":"YYYY-MM-DDTHH:MM:SS","act_hours":[{"act":1,"from":"YYYY-MM-DDTHH:MM:SS"}],"threads":[{"id":"H1","weight":"major | minor","line":"the matter, as someone watching would name it","confrontations":["C.."],"opens":{"act":1,"when":"early | late"},"returns":[{"act":2,"when":"early | late"}],"head":{"act":3,"when":"early | late","made_so_by":"F.. or W.., or 'to be written' if what comes from outside must supply it"},"waits_on":["H2: why"],"rests_on":["ids, or sketch"]}]}
`returns` is empty for a thread that does not come back; `head` is left out for a minor thread that only recurs.
<!-- end -->

### 6. What comes from outside, and what lies about
<!-- prompt: outside -->
Write what comes from outside, and what lies about as the play opens.<<dangers>>
{"events":[{"id":"W1","at":"YYYY-MM-DDTHH:MM:SS","happens":"one plain sentence","to":["every one of the cast it reaches"],"rests_on":["ids, or sketch"]}],"things":[{"id":"T1","thing":"two to five words","place":"a listed place, or leave out","holder":"the one of the cast who has it, or leave out","says":"what is written on it, if anything","shows":"F..","rests_on":["ids, or sketch"]}]<<style>>}
<!-- end -->

Where the world has dangers of its own, these two fill the gaps `dangers` and `style`; elsewhere the gaps are empty.

<!-- prompt: outside_dangers -->
 Then say how often this world's own dangers should come upon them: <<styles>>.
<!-- end -->

<!-- prompt: outside_style -->
,"style":""
<!-- end -->

### 7. The check
One reading of the whole.

<!-- prompt: check -->
You did not write this play book. Judge it, on the grounds for rejection only. Cite parts by id (the question is Q), say which scene could not be played and why, and name the part where the fault ENTERED. Most parts should pass; if all do, give an empty list.
{"faults":[{"ground":"inconsistent | no freedom","parts":["ids"],"scene_stopped":"","why":"","at_fault":"one id"}]}
<!-- end -->

### 8. The redo
Once, and only if the check found something. What is left after it is played.

<!-- prompt: redo -->
These faults were found:
<<faults>>
Rewrite the parts at fault (<<ids>>) so that each fault is gone at its source, and any other part that can no longer stand because of your change, the sentence that tells the play and the question among them. Give each rewritten part whole, in the same form, with the same id, and no longer than it was; leave out the parts that stand. An event or a thread that is rewritten keeps to the acts' hours: an event stays inside its thread's span. The sentence, if it must change, is {"id":"S","in_a_sentence":""}; the question, {"id":"Q","question":""}.
{"parts":[]}
<!-- end -->

## An act

Written in one call just before it is played, from the book and from what was really played. This prompt stands alone: the method above is not sent with it.

<!-- prompt: act -->
You are writing act <<number>> of <<acts>> of an improvised play, just before it is played. Each scene is played as you settle it: its people, its place and hour, what it is to settle and what each of them wants are nobody else's to change. A stage manager writes only how it opens, for where things stand at that moment, and actors play it. The aim is a performance as good as a successful professional production of its kind.

## The kind of play
<<kind>>
The one whose play it is is before the audience in most of every act.

## The one rule
Write what situation these people are thrown into. Never write what a person of the play will do, say, choose, admit or feel on stage. Bringing people into the same room is yours; what comes of it is theirs.

<<sketch>>

<play_book>
<<book>>
</play_book>
The play book was written before anyone had played. No character knows of it.

<where_the_play_stands>
<<standing>>
</where_the_play_stands>
This is the record of what was played. Where the book supposed otherwise, the record is what is so. What each lead is privately after is that person's own; where the book guessed another want, the person's own stands.

## This act
<<purpose>>
- Three to five scenes, each a situation that brings these people together now, for a reason of their own lives that anyone watching would believe.
- The threads say which matters are before the audience in this act. Put those that open, return or come to a head in it, and look at who has not yet been in a scene with whom. Each scene says, under "threads", what it does for every thread it touches.
- Where a thread opens or returns and its head is later, the scene keeps short of the head. It lets the audience see that the matter is there, by what lies in the room, by what arrives, or by what someone there has cause of their own to say or ask; those it lies between may meet over something smaller and settle that, or not meet at all. What is hidden in the thread stays hidden from those it is hidden from, and whether it comes out is not among what such a scene is to settle.
- Where a thread comes to its head in this act, a scene is set at the hour that makes it so, in a place where one of those it presses on must do something about it before another it matters to. What each does about it is then done on stage: no head falls in the hours between scenes.
- What a scene is to settle is a matter that someone in it comes wanting settled, of another who is there: something they will ask for, offer, tell or refuse of their own accord, going by what they know and want. A matter that nobody in the scene has cause to raise is not that scene's.
- Where what was played has already brought a thread to its head, it is past: go on from it.
- This act's scenes fall in its own hours as the book gives them, or as near as what was played allows; the last scene of the last act is at or before the hour the play ends.
- People who meet again do so over something changed since they last met.
- Each scene comes because of something: what was done, said, hidden or promised in what was played, or what comes from outside, gives these people reason to be here now. What was played and has not yet had its consequence is taken up before anything new is brought in.
- Nobody knows what neither the play book, the world nor what was played has given them a way to know.
- A confrontation already put goes on in this act, or is seen to wait for a reason.
- What was played stays played: a thing told, found, handed over or refused is past, and the play goes on from it. A secret that has come out is no longer one.
- A scene may follow from an earlier one of this act having taken place, never from how it fell: its set-up says only what will be so either way, and nothing of what anyone chose, did or left undone, in that scene or in the hours since.
- What comes from outside happens at its hour whatever anyone does. A scene may be set to catch it or to follow it; no scene makes it happen.
- Only people of the cast are in a scene, and one of the leads is in each.
<<rules>>

## The hours
Every scene has its own date and hour, at or after now, in order. Between two scenes hours may pass, even a night: nothing is done in them but eating, drinking and resting, and what comes from outside. Each scene is played at the hour you give it. People walk between places, and the walk takes the time shown under Places: a scene at another place than the one before it has an hour that leaves its people time to get there, and where the hour is sooner than they can arrive, the scene opens when they do. What a set-up says of the time of day is so at the scene's own hour.

## Places
<<places>>

<<body_rule>>

## Form
One JSON object:
{"act_title": "",
 "focus": "<ten to twelve words: what this act is about, as all of them could see it>",
 "stakes": "<ten words: what they stand to gain or lose here, as all of them could see it>",
 "roles": {"<each lead>": "<what this one brings to the act, ten words; told to that actor alone>"},
 "to_lose": {"<each lead>": "<what this one stands to lose now that it did not before>"},
 "act_pre_state": "<how things stand as it opens, concrete>",
 "act_post_state": "<one or two open matters the act puts, as 'Whether ...' or 'What ...', with no answer>",
 "scenes": [
  {"scene_title": "",
   "location": "<a place named under Places, exactly>",
   "time": "YYYY-MM-DDTHH:MM:SS",
   "duration": <minutes, 10 to 30>,
   "tempo": "calm" | "tense" | "urgent",
   "kind": "confrontation" | "shared job" | "lull" | "confession" | "play",
   "characters": {"<Name>": {"goal": "<one line: what this one wants of another who is there. The want only, not how it is gone about>"}},
   "action_order": ["<Name>, once for each turn at leading the scene, in order>"],
   "pre_narrative": "<twenty words: what throws them together here and now>",
   "post_narrative": "<twenty words: the one or two matters the scene is to settle, as 'Whether ...' or 'What ...', so that either answer could be seen or heard on stage, with neither given. Each is what one of those in it comes wanting of another, as that one's goal says; none is whether something comes out that a thread keeps for a later head>",
   "confrontations": ["<ids from the play book that this scene puts>"],
   "threads": {"<id of each thread of the play book that this scene touches>": "opens" | "returns" | "head"},
   "new": "<what has happened since they last met, or what brings them together for the first time, and where it was played or that it comes from outside>"}]}
Every character in a scene is shown its title, pre_narrative and post_narrative, and everyone is shown the focus and the stakes: these say only what all of those people could see or know, never what one of them keeps back. A goal holds nothing its owner does not know.
<<again>>
Answer with the JSON object and nothing else.
<!-- end -->

The gap `purpose` is one of these, by where the act stands in the play.

<!-- prompt: act_opening -->
The first act. We meet these people in the middle of what they do and want, as something comes to press on them that cannot be left as it is. Its scenes let an audience see what each wants of the others, what is now unsettled, and what it could cost whichever way it falls.
<!-- end -->

<!-- prompt: act_middle -->
The act in which it gets worse. What was played has cost somebody something: start from that. What people have been keeping from each other is now in the same rooms as those they keep it from, and nobody can go back to how it was as the play opened.
<!-- end -->

<!-- prompt: act_resolving -->
The last act. It brings what is still open to the place where it must fall, with those it matters to most in the room, and puts the question of the play squarely. Which way it falls is theirs. The last scene leaves room, once it has fallen, to see how these people now stand.
<!-- end -->

A scene that cannot be set as it was written comes back to its writer, once.

<!-- prompt: scene_again -->
You wrote an act of an improvised play, and it is being played. The stage manager, setting one of its scenes, reports that it cannot be played as you settled it. The scene is yours: nobody else may change it. Decide what becomes of it.

## The kind of play
<<kind>>

<<sketch>>

<play_book>
<<book>>
</play_book>

<the_act>
<<act>>
</the_act>

<the_scene>
<<scene>>
</the_scene>

<the_stage_manager_reports>
<<why>>
</the_stage_manager_reports>

<where_the_play_stands>
<<standing>>
</where_the_play_stands>
This is the record of what was played, and it is what is so.

## Places
<<places>>

- Keep the scene as it is where the report is mistaken, or where what it names does not stop the scene being played.
- Write it again where what the scene is for can still be put: with those who can be there, at a listed place where it can happen, at an hour at or after now. It keeps what it does for the play's threads, and what it is to settle is still a matter that someone in it comes wanting settled, never how it falls.
- Drop it where everything it was for has already happened on stage.

One JSON object, one of:
{"keep": true}
{"drop": true}
{"scene": {<the scene, whole, with every field of the scene above>}}
Answer with the JSON object and nothing else.
<!-- end -->

The gap `again` is empty, or this when the last answer could not be used.

<!-- prompt: act_again -->

Your last answer could not be used: <<fault>>. Write the whole act again, corrected.

<!-- end -->
