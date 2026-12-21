## ImprovAI[^1]: All the World's a Play

### Version 6: one writer (December 2026)

Through version 5 this project divided a play the way a theatre does: a playwright planned, and separate model actors, each knowing only its own part, played every scene turn by turn inside a simulated world. Version 6 drops that. A play is now written by one writer, scene by scene, from a plan of the whole play and from everything written so far.

We did not want this result, and tested it for a day before accepting it. All readings below are blind: readers (Claude Opus, given only the text) did not know which version they were reading, sets were rotated, and marks run from 1 to 5, where 3 is competent, 4 is good and 5 is a professional production.

| What was compared | Result |
|---|---|
| An opening scene: the turn-by-turn engine, against one writer given the same plan | 1.5 against 4.4 |
| The engine with better models for its lines; with its beats or its settling rules taken away; with its dead turns cut out | none above 3.5 |
| Separate actors, each a strong model with only its own part, with no engine around them | about 3.0; they spend the play's secret in the first scene |
| A first act of a second play | engine 1.5; one writer 4.25 to 4.5 |
| A whole play in three acts | engine 1.4 (it stopped in act 3); one writer 4.0 to 4.4 on two different plays |

One writer's whole plays were good scene by scene and weak in three places, all of them in the last act: what was hidden came out by a slip or a lucky arrival, people who had opposed each other all play gave way at once, and what a person knew drifted between acts. Three changes answered that, each tested on whole plays:

1. **The last act's planner is told what a last act owes the play**, and every act's planner first sets down who knows each hidden thing and what is still open. Readers preferred the new ending in 11 of 12 readings of four plays.
2. **The play book is drawn twice and readers choose.** A book now says how each hidden thing could come out by someone's choice and what that would cost, and what decision the play puts to each lead. Readers chose a new book over the old engine's book six times out of six.
3. **The same guidance is carried through every act.** Whole plays made this way were marked 4.1 and 4.5, against 4.0 for the best earlier versions of the same two plays, and the last act became the strongest act.

What is still wrong: four or five turns a play rest on convenience (a letter reaches the right hands, a bell strikes on the hour); about four threads a play are dropped; the first act is the weakest; and a play cannot bring on someone its play file does not cast. Two plays and one writing of each is a small sample. The plays in these comparisons were written by Claude Opus working from the same prompts inside a test harness; the program below puts those prompts behind one command, and has since written *Lost* end to end twice.

What this means for the question the project began with, whether simulated people immersed in a situation make choices worth watching: as built here, they did not, and a single writer who holds every part did far better. The play book survives from the earlier work, and so does its rule that a plan says what situation people are thrown into and never which way anything falls.

**Since the 6.0 tag (20 December 2026).** The first play the program wrote, *Lost*, was read by an outside critic and by its author. Some of what people kept back had no reason behind it (a man sat on a page that showed the place was deadly while a woman walked toward it), and the play's own mystery, how the two came there and how they get out, was held by nobody and so never reached the page. Four changes followed:

1. **A hidden thing is of one of two kinds, and the book says which.** *Kept*: someone knows it and does not tell, for a reason of their own that the play file supports, at a price that rises; what a person would simply say, they say. *Unknown to all*: nobody knows it, and it comes to light by what someone chooses to go after, at a risk to themselves.
2. **What is written is a screenplay**, so a scene may be set anywhere the world of the play file holds.
3. **A scene is as long as its turn needs**, from under a page to three, and an act has two to five.
4. **A gesture, phrase or exchange already used is not used again** unless it now goes differently.

The writer also has its own copy of the book method in `src/writer/method.md` and no longer reads the old engine's file.

Tested blind, old method against new, two books of each on five plays of different kinds, two readers a play (marks are the mean of four):

| Play | Kind | Old | New |
|---|---|---|---|
| alex | short comedy, one lead | 2.5 | 3.4 |
| laTerreButeau | realist drama | 3.0 | 3.6 |
| lost | romance with a mystery | 3.1 | 3.4 |
| ABetterLife | screen comedy, many leads | 3.5 | 3.5 |
| bellona | art-house, dreamlike | 3.25 | 3.25 |

A new book was first in nine of ten readings. Two books a side is few: the gap between two draws of one method (4.0 and 2.5 on bellona) is wider than the gap between methods, so the level results and the small gain on lost are within noise. A whole *Lost* written the new way was preferred to the first by four readers of four, in both reading orders: no silence its person would have broken, no repeated scene, the opening's questions answered on the page, and an ending decided by the two leads where the first was decided by a helicopter. The same four found its mystery spent by the end of act one and its last act gentle, and one worn gesture replaced by another.

Not fixed by this: a book still invents a kept secret for a play that gives none (every book of alex, old and new, has one person secretly altering another's application); in most books the main matter could be out in act one and only a deadline holds it; threads are still left without a head.

**On Opus 5.6 (21 December 2026).** The writer moved to Opus 5.6, whose books and act plans blind readers put above Opus 5.5's. Its books still loaded most of what was hidden on one person, so that the play threatened to be one confession after another. Two changes followed:

1. **A book hides only what a matter turns on.** A fact may now be *known*, which presses on people all the same; no one person keeps most of what is hidden; and most of a lead's decisions are whether to do, give up or refuse something, not whether to tell.
2. **By the end of act one the audience can tell what the play turns on.** The planner of each act writes down what the audience will have seen that someone in the story has not.

Tested blind on four plays, each change apart, two readers a play (marks are means, old then new):

| Play | Book, mark | Decisions that are deeds | Act one plan, mark |
|---|---|---|---|
| lost | 3.5, 3.75 | 55%, 76% | 3.5, 4 |
| ABetterLife | 3.75, 4.1 | 60%, 94% | 3.75, 4.25 |
| alex | 3.4, 3.6 | 34%, 68% | 3.25, 4 |
| laTerreButeau | 3.75, 3.9 | 69%, 88% | 3.5, 4 |

All eight readers of the plans preferred the new one. The gain in the books' marks is smaller than the gap between two draws of one method; the gain in deeds is the firmer one. Two books and one plan a side is few.

Read joined, each side planning act one from its own book, the new method did not clear the bar set for it: readers put it first on ABetterLife and alex, the old method first on lost, and split on laTerreButeau. No reader marked a new book below the old, but on three of the four plays the scenes of the new act one followed less from one another. The act planner is now also told that each scene starts from something an earlier one changed: two plans a side on the same four plays, scenes that followed from the one before rose from 40% to 58% and the mean mark from 3.4 to 3.6, the second less than the gap between two draws. No whole play has yet been written with both changes.

### How it is built

Everything asked of the model is in one file, [`src/writer/method.md`](src/writer/method.md). The program, [`src/writer/write_play.py`](src/writer/write_play.py), holds only the order of the steps.

| Step | What it makes |
|---|---|
| The play file | The author's people, their histories and wants, the places, and a sentence on what kind of story it is. Read as text. |
| The play book, drawn twice | The question; the facts, whether each is kept, unknown to all or known, who knows it, why a keeper keeps it, and how what is hidden could come out by someone's choice; the decisions put to each lead; the oppositions; the threads and when each opens, returns and comes to a head. One call a book, by the book method in `src/writer/method.md`. |
| Readers choose | Three readers mark the books blind, and one is written. |
| The plan of an act | Written just before the act, from the book and from what has been written: who knows what, what is open, what the audience will have seen that someone in the story has not, and two to five scenes, each with where it is set and what it is to bring to a head and never which way. |
| The scenes | One call a scene. The writer has the play file, the book, the act's plan and every scene before it, as written. Nothing is summarised. |

There is no simulated world in this version: no map, clock, record of what is so, or character objects. Consistency is carried by the text itself and by each act's note of who knows what.

**Performing one.** [`src/writer/perform.py`](src/writer/perform.py) is a small local server with one page. It has a play file written and plays each scene line by line as soon as it is written, while the writer works on the next; or it plays a run already written. Beside the text a panel for each person follows the scene being played. A **Book** button sets the open run as a book (below) and opens it.

- *Pictures.* A portrait of each person and a picture as each scene opens, made by the local picture server from the play's own text (its style line, how it describes the person, the scene's heading and opening description) with no model call. A person's face in a scene picture is not matched to their portrait.
- *Voice.* A button has each spoken line said aloud by ElevenLabs, and the play waits for it. Each person is given one of the account's voices by one model call when voice is first switched on.
- *Talking with a person.* Any person can be talked with from outside the play while it runs. It is a call of its own that reads the run folder and writes only its own chat folder: the writer never sees it and does not wait for it. The person knows only what they could know up to the line now on the page, even when the writer is scenes ahead. Tried on nine questions with two blind readers, no answer used anything its person could not have known.

**Reading one.** [`src/writer/play_page.py`](src/writer/play_page.py) sets a written play as one HTML page and a PDF, with no model call: an act is a part, a scene is a chapter, and the text is as written. If the performance made pictures, the book has a page of the people and a picture at the head of each scene; it makes none itself. Beside the text a panel for each person follows the scene being read. It shows two things and labels them apart: from the page, the person's lines in the scene; from the act's plan, what the writer gave them to want there and what the plan says they know as the act opens. The plan is the writer's intent and not a record of the person's mind.

**Each person's own account.** [`src/writer/accounts.py`](src/writer/accounts.py) asks each person, at the end of every scene they were in, how things stand with them: what is on their mind, what they want, how they stand with each of the others, what they keep back and what they are not sure of. The person is given only what they could know: what the play file says of them, the facts the play book lists them as knowing, what the plans gave them to want, and the text of the scenes they were in. The page shows the accounts in a tab of their own. They are for the reader and are never given to the writer. Tried on nine cases from one play with three blind readers, no account used a hidden fact its person had not been given; the faults were small slips about who said or did what. The accounts program has been checked without calling the model and has not yet run on the API.

### Running it

```
pip install -r src/requirements.txt
python src/writer/write_play.py src/plays/ABetterLife.py
```

It calls Claude Opus 5.6 on the Anthropic API and needs `ANTHROPIC_API_KEY` (or `CLAUDE_API_KEY`) in the environment or in `~/.config/secrets.env`. A play is 16 to 19 calls; the two written so far cost $3.77 and $2.59. The run's folder, under `~/.local/share/alltheworldaplay/written/`, holds a copy of the play file, the books, the readers' choice, each act's plan, each scene, `play.txt` and `usage.json` with the cost. A run that stopped is taken up with `--resume <folder>`; `--dry-run` makes no call and writes what the next step would send.

To watch a play as it is written, with pictures, voice and talk, start the server and open the page it names:

```
python src/writer/perform.py
```

Pictures need the local picture server (`src/utils/klein_serve.py` on port 5008, or a Bonsai server on 4001); voice needs `ELEVENLABS_API_KEY`. Without either the play goes on without them. Each thing said to a person is one more model call.

To set a written play as a book instead:

```
python src/writer/play_page.py <run folder> --title "A Better Life"
```

This writes `play.html` and `play.pdf` into the run folder; the PDF needs Chrome or Chromium. To add the accounts, run this first; it is one call for each person in each scene, about forty for a play, and we expect two to four dollars:

```
python src/writer/accounts.py <run folder>
```

### Before version 6

Everything below describes the turn-by-turn engine of versions 1 to 5. Its code is still in `src/sim` and still runs, but it is no longer where the work is going. It is kept here as the record of what was tried.

### What we think a play is, and what we are trying to find out

A play is not a text. It is people who want things, put where those wants are tested, with an audience watching what they do. The writing that matters most is done before a word of dialogue exists: who these people are, what each holds to and holds dear, what is pressing on them tonight, and when each thing falls due. Given that, the lines are what such people would say.

So we do not ask a model to write a play. We divide the work the way a theatre does, and keep each part to its own job:

- an **author** makes the people and the place (the sketch);
- a **playwright**, working more like a composer than a novelist, decides what is hidden, who is set against whom, which matters are major and which minor, and when each is opened, returns and comes to a head (the play book);
- **actors** decide everything their characters do and say;
- a **world** keeps what is so, and nobody may write over it.

The one rule that holds it together: the book says what situation people are thrown into, and never what anyone will do, say, choose, admit or feel. Bringing people into a room is the playwright's. What comes of it is theirs.

What we are trying to find out:

1. **Whether simulated people make choices worth watching.** Give a model actor wants, a memory, a past and a present pressure, and immerse it in a situation. Does it do something an audience would lean forward for, or only something plausible? This is the cognitive question, and the reason the project exists.
2. **What has to be supplied from outside for those choices to add up to an evening.** Free actors in a consistent world produce coherent, quiet scenes. A performance needs an arc that covers the whole of it: nothing spent too soon, nothing left too late. We want to know how little structure achieves that, and where it must come from.
3. **How to tell.** The standard is a successful professional production of its kind, and we are a long way from it. Two books from the same method differ more than two methods do, single readings mislead, and a reader tends to prefer whichever copy it read last. So we count first, compare blind and in pairs, and write the measure down before the test.

### What a play needs

This list is what the work so far has taught us to supply. Each item names where it comes from.

- **People, not roles.** A person needs more than a job and two wants. They need something that made them, something they hold to (a thing they will not do, or will not give up), someone or something dear, and something unfinished. Without a stance there is nothing a situation can test. *The sketch: a short backstory for each lead.*
- **Something that presses.** By the end of a first act something cannot be left as it is, there is more than one way it could fall, and each would cost someone. That covers a plot to be resolved and a person to be tested alike. We set an earlier wording, built on "the question of the play", against the first acts of Romeo and Juliet, Hamlet, Tartuffe, The Misanthrope, Rosencrantz and Guildenstern Are Dead, On the Waterfront, My Fair Lady, King Lear and Othello, and most of them failed it. *The play book: its premise and confrontations.*
- **A way for the hidden to come out.** Our plays turn on something hidden. That only works if its coming out would cost someone dearly, it can travel without its keeper's leave, those it lies between have cause to meet, and something makes it matter now. This is our house means, not a definition of drama. *The play book: the premise.*
- **Time, composed.** Several matters run at once, at different lengths. A major one opens in the first act and comes to a head in the last. Minor ones are shorter, may return, and may only colour the others. They do not all open together or come to a head together, and a first act leaves the play unspent: the meeting an audience most waits for has not come. *The play book: its threads, and the hours of each act.*
- **Freedom.** No scene may depend on someone making one particular choice. People yield under pressure and that is not a fault; what matters is the pressure, the cost and the timing. *The actors, and the rule above.*
- **Who knows what.** A character knows only what it has come by, and the way is said. The audience may know more than a character does, and often should. *The world's record.*
- **A world that holds.** A canteen emptied stays empty. A secret told is no longer one. *The world.*
- **A kind of play.** A comedy of manners and a period drama are judged differently and should be written differently. *The sketch: one sentence, told to the writer of the play book and of each act.*
- **Lines worth hearing.** The least solved. A particular voice in the sketch helps more than anything we have done downstream.

### How the engine was built

```
sketch  ──►  play book  ──►  act  ──►  scene  ──►  actors' turns  ──►  world  ──►  record
(author)     (before the     (just before          (each chooses       (rules what      │
              play opens)     it is played)          for itself)         happens)       │
                  ▲              ▲                                                      │
                  └──────────────┴──────────── what was really played ◄─────────────────┘
```

**Before the play opens**

- **The sketch** is a short Python file in `src/plays/`. It holds each person's description, backstory, voice and drives; what stands between people as the play opens; where everyone is; one sentence on what kind of play this is and whose; and the world they are in. It holds nothing of tonight's plot.
- **The play book** is written once, in eight model calls, from the sketch alone:
  1. the oppositions among the cast;
  2. six premises, each with the facts behind it and who knows each fact;
  3. one premise chosen;
  4. its confrontations: the matter between two people, what each wants of the other, and what giving way would cost;
  5. the threads: which matters are major and minor, the act in which each opens, returns and comes to a head, the hours each act covers, and when the play ends;
  6. what comes from outside and at what hour, and the things lying about that show a fact;
  7. one reading by a judge that did not write it;
  8. one redo of what that judge found, with its reasons.

  What a book is and how to write one are in a single file, `src/sim/book_method.md`. The planner (`src/sim/book_planner.py`) is a harness around it: it holds the order of the steps and the form the engine needs, and nothing about plays.

**As it is played**

- **Each act** is written just before it is played. Its writer is given the kind of play, the people, the book's confrontations and threads, and the record of what was really played, with the lines as spoken. It writes three to five situations: who is thrown together, where, when and over what. It may not build a scene on how an earlier one fell.
- **Each scene** is fitted again to the stage as it stands when it opens: where people are, what hour it is, what their bodies need.
- **Each actor** has a past, drives whose pressure rises and eases with events, memory, an emotional stance and a private pursuit. It chooses its own goals, acts and words. Three models share the work: one decides what a turn is to do, one says most of the lines, one does the rest of each part.
- **The world** rules what each deed and line does, from its own stated facts, before anyone sees it. It keeps the one record of what is so: bodies, belongings, places, what has been said and who heard it. A character knows only what that record gives it a way to know.
- **What was played goes back in.** The next act is written from the record, so a secret that has come out is no longer one, and a thread that came to its head early is past.

**Around it**

- **A person can sit in the Director's chair** and decide in the engine's place at any level, for any character.
- **Every run writes a trace** of each call, line, ruling and change. The tools that score, compare and print plays read only that.
- **Readers.** A performed act is rendered without its plan and read blind, in pairs and in both orders, against a written statement of what a first act is for.

Who decides what, level by level, is in [`docs/who-decides-what.md`](docs/who-decides-what.md).

### Back in development (November 2026)

Version 3.0 of this README said I had probably reached the end of what the architecture could do. I was wrong about that, or at least early. After sixteen months away I came back, ran `lost`, handed the transcript to a writing instructor, and got a C. The characters were not the problem. The play kept contradicting itself: a man offered water he did not have, a boar was struck five times after it had run off, a shoulder was bandaged on a body the world said was unhurt.

So this is an overhaul, in progress. It is now on `main`, and it is not finished. This page says what has changed, what works today, and what does not.

cheers - Bruce

### Version 5: a play book (December 2026)

A performance can now be planned from a play book. Before the play opens, a planner writes the whole play out from the sketch: who is set against whom, what is so behind the play and who knows it, the confrontations that follow, what comes from outside and when, and the things lying about that show a fact. Each act is then written just before it is played, from the book and from what was really played. The book never says what a character will do. It says what situation they are thrown into.

- **The method is one file.** What a play book is and how it is written are in `src/sim/book_method.md`. The planner reads it as a play starts, and the code around it is only a harness. Change the file and the next play is written the new way.
- **Eight calls.** Oppositions, six premises, one chosen, its confrontations, the threads, what comes from outside and what lies about, then one reading by a judge that did not write it and one redo of what that judge found, with its reasons. (Seven until the threads were added on 18 December.)
- **What a hidden thing needs.** A premise has to give its secret four things: someone its coming out would cost, a way to travel that is not its keeper's choice, a reason for those it lies between to meet, and something that makes it matter now.

How far to trust it. Books were compared blind, by Claude Opus on unlabelled copies, on three sketches (`ABetterLife`, `laTerre`, `dilemma`), with the measure written down before each test:

- Two books from the same method and sketch differ a great deal, and one comparison shows nothing. An earlier change that looked like a clear gain on one play was worth nothing over eighteen books.
- The judge and its redo leave a book better: 14 of 18, with 2 worse.
- Premises written to the four needs were preferred to the old ones in 16 of 18 pairs.
- Whole books from those premises were preferred in 11 of 18 pairs, with 5 against and 2 split. I had set 13 as the bar, so this is a lean and not a result.
- One three-act performance has been played from a book. Its second act had the best scene so far and the play as a whole did not work: scenes repeated, and what was hidden never came out. A better book does not yet make a better performance.

It is the only planner: the older one, with its director and playwright, was taken out on 19 December.

### Since version 5 (18 December 2026)

Two first acts were read blind by five readers, four of them Claude Opus and one an outside model. All five preferred the same one, which I had not. Tracing why led to these changes. Most were tried only on written books and act plans, one book per version, so read the counts as direction.

- **Backstories.** `ABetterLife`, `bellona` and `laTerre` now give each lead what made them, what they hold to, who is dear and what is unfinished, drawn loosely from the works they are named for. Before, two rivals were the same sentence with the names swapped. The next book written drew its costs straight from the new lines ("breaks his claim to be an honest man who has not yet lied to her face").
- **Drives follow the backstory.** They are still the engine's live record of what a person wants and how hard it presses. Their wording now comes from who the person is.
- **Threads.** The book says which matters are major and minor and when each opens, returns and comes to a head, by act and by the clock, and how long the play runs. Without threads the act writer spent the play's main collision in the first act in five plans of nine. With them the main collision was held back in five plans of six. Once each act was also given its hours, what comes from outside fell in the act its thread belongs to; before that, a courier handed the lead the play's secret on the first morning.
- **A kind of play.** Holding the collision back tends to take the lead off the stage with it. One sentence in the sketch saying what kind of play it is and whose it is brought her back when the act writer was shown it. It is now told to the writer of the book and of each act, in place of a fixed "Broadway play or short Hollywood comedy".
- **One act played.** The first act from a book with all of the above was performed (901 model calls, 34 minutes, about six dollars) and read blind by four Claude Opus readers against the earlier favourite, two in each order. Three of four preferred the new one. All four found its people the more particular, which is what the backstories were for, and none said it had spent the play. All four also named the same two faults, and neither is the book's: one scene ran three times too long with nothing changing in it, and the last scene contradicted what had been played. So the limit has moved from the plan to the playing. One act, one pair: a lean.
- **Housekeeping.** The play book is the default planner. A drive is no longer tied to the body by matching words in its text. Some dead code is gone.

### Read one

A performance can now be made into a small book: the text as it was played, an act a part and a scene a chapter, with the pictures shown during the performance. Nothing in it is rewritten.

- *Lost*, a play in four acts, as performed on 23 November 2026: [read it in the browser](https://htmlpreview.github.io/?https://github.com/bdambrosio/AllTheWorldAPlay/blob/main/docs/books/lost-20261123-110149/book.html) or [as a PDF](docs/books/lost-20261123-110149/book.pdf). The HTML file itself is [here](docs/books/lost-20261123-110149/book.html); it holds its own pictures, so it can be saved and opened anywhere.

That performance took an hour and cost about five dollars in model calls.

### Coming next: plays in several parts

That book ends with a woman who will not say what she is hiding from, a tin of store-bought matches in a forest with no roads, and two people who still do not know how they got there. I wanted the next part and there was no way to ask for one: when a performance ends, nothing is kept that it could be picked up from.

So the next piece of work is a performance that continues. At the end of each part the state of the play is written to a readable file (what is so, who knows what, what everyone holds and has promised, the clock). On request, the director reads it and opens the next part: a new question taken from what the last part left open, starting when it judges best. Nothing of this is built yet.

### What it is

ImprovAI is a stage for improvised plays performed by AI actors. Given a short scenario, it:

- builds a cast of cognitively deep characters, each with a past, drives, memory, emotional stance, goals and plans (my main research interest);
- lets each character choose how to act at the Act, Scene, Goal, Task and Action levels;
- coordinates them through a Director into a narrative of acts and scenes;
- lets a human take the Director's chair at any of those levels, for any character.

Underneath is a small simulated world the actors live in. That world is where most of the new work has gone.

![Play screenshot](docs/images/WebworldMain.png)

Older sample replays are at [demo](https://demo.tuuyi.com), with more background in the [slide show](http://www.tuuyi.com). Both predate the overhaul.

### What the overhaul is about

**The world is the authority.** The old engine let every LLM call write freely about the world, then fed that text back to every other call as the situation. Whatever a narrator once wrote was true from then on. The new rule is that the world keeps the record and everything else is held to it.

- **A world that keeps count.** Each play runs in a world (forest, farm, city, lunar base and others) that tracks bodies (thirst, hunger, fatigue, injury), what each character carries, places and what can be done at them, what has been used up, and dangers. What an act does to them is ruled by a model from the world's stated facts, and kept; there is no list of permitted actions.
- **What a line or a deed does is ruled before anyone sees it.** A model is given the stage as the world records it, and what the speaker has lived and been told, and rules what happens: what changes, what cannot be done, and what the page says.
- **A director, and a question.** Before each performance a director writes, from the sketch, the question the play stands on that night, and settles what is so behind it: a few facts, the things that show them, and sometimes one more person who knows a part. What the cast does about it is theirs. Every night gets a different answer, so every night is a different play.
- **New things are made real or refused.** When a plan or the director brings in something new, it is put in the world's own terms and becomes real: an injury is in the body, a pool can be drunk from. A character's own action can produce an ordinary prop (a farmer's sickle) but cannot conjure water, a weapon or a cure. A refusal is followed through: the actor is told, bystanders see a failed try, and the page shows what happened instead of what was meant.
- **Plans are fitted to the play as it stands.** Each scene is written again just before it is played, for where the cast is, what time it is and what their bodies need.
- **Speech is held to what a speaker must know.** A character may be wrong about the world and may lie on purpose. If it is mistaken about its own hands, its own body or what it is doing, the actor is asked once whether it meant it. What it then says stands, and no claim is taken for fact.
- **One continuous clock and stage.** Scenes follow one another in place and time. Walking takes time and is shown. Nobody is teleported back to a spring they left an hour ago.
- **Drives that move with events.** What a character takes in raises or eases its drives, one appraisal per turn.

**Measurement.** Every run writes a trace of what was said, done, settled and checked. Tools in `tools/` run a play headless, score it, and put it in front of LLM judges. I also grade by hand: paste a transcript to a model with the instruction to grade as an instructor in a beginning creative writing class.

### Where it stands

On that informal instructor scale, three drafts of `lost` over the course of this work went C, C+, B. That is one play, one grader and a handful of runs, so read it as a direction and not a result.

What is better:

- Needs are met once and stay met. Things stay with whoever holds them.
- Scene set-ups match where the characters actually are.
- The two leads sound like different people.
- A danger scene now holds together, in the one run where I have watched one closely.

What is not done:

- The plays are quiet. Coherence came partly from less happening. The director may now bring on a real danger, rarely, and that is new and lightly tested.
- The clock moves slowly. A play that wants a night often ends in the early afternoon.
- Outcome lines and act summaries shown to the audience are still unchecked model text.
- The checks make mistakes of their own, in both directions. Most of the recent work has been finding those.
- A performance cannot be continued (see above).
- Only `lost`, `bellona`, `laTerre`, `ABetterLife` and `VaccumLine` have been run on the current code. The other plays have not.
- Model calls think before they answer, except the simple mechanical ones. How much that helps has not been measured.
- The containers and the hosted demo are from the old version.

### Running the engine

The current setup is a local image server, the Python backend and the React UI, with hosted models. It has been run on one machine, mine. Expect to adjust things.

Three models share a play, set in `src/plays/config.py`:

- Claude Sonnet 5.6 (`CLAUDE_API_KEY` or `ANTHROPIC_API_KEY`) plans the play, rules on its set-ups, deeds and lines, and decides what each character does with its turn in a conversation;
- GLM-5.3 on Fireworks (`FIREWORKS_PROJECT_KEY`) says most of the lines, knowing only what the turn is to do, the character's voice and the talk so far;
- GLM-5.3-Flash, also on Fireworks, does the rest of each part.

`ATWAP_LLM=vllm ./start-local.sh` plays the parts on a local model instead (an OpenAI-compatible server on port 5000), and with `ATWAP_PLAN_LLM=same ATWAP_LINE_LLM=none ATWAP_DIRECTOR_LLMS=vllm` as well that model does everything, so no keys are needed; the plays are much weaker that way.

A play has the whole play thought out as a play book before it opens (a minute or two), and each act written from the book and from what was really played; the book is shown in the Director's Chair and kept in `~/.local/share/alltheworldaplay/books/`. `ATWAP_BOOK=<path>` with it plays a saved book. `ATWAP_SEED=<seed>` repeats a performance's dice (the seed is in its trace), not the models' words.

You need:

- the keys above in `~/.config/secrets.env`;
- a GPU with room for the image server (FLUX.2-klein, about 8 GB, or a Bonsai image server already running on :4001), or `NO_IMAGES=1` for grey placeholders;
- Python 3.13 and `uv`, Node and npm.

```
git clone https://github.com/bdambrosio/AllTheWorldAPlay.git
cd AllTheWorldAPlay

uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r src/requirements-local.txt
(cd src/sim/webworld && npm install)

NO_TTS=1 ./start-local.sh        # image server :5008 (or Bonsai, if up), backend :8010, UI :3000
```

Then open http://localhost:3000, click Plays, pick a play, Load, and Run. Planning the first act takes a minute or two before anything appears.

- `start-local.sh` reads API keys from `~/.config/secrets.env` if that file exists. `ELEVENLABS_API_KEY` enables voices; `NO_TTS=1` runs without them. Its warning about no server on port 5000 can be ignored when the parts are played by a hosted model.
- The other providers listed in `src/plays/config.py` (Gemini, Grok, OpenRouter and others) worked in version 3.0 and have not been tried since the overhaul.
- **Make Book** in the control panel makes the book of the loaded run and shows where it is.
- The older full install (`src/requirements.txt`, the Dockerfiles) is out of date.

### Using the UI

- **Step** plays one beat; **Run** goes on from beat to beat; **Pause** stops when the beat being played is over. The line under the buttons says where the play stands.
- The tabs at upper left show each actor. **Explore** opens a deeper view of that actor's state, including a chat tab: what you ask there is answered outside the play, and nobody in it hears.
- The **Director's chair** at lower right lets you decide in the engine's place: acts and scenes for the whole cast, goals and actions for each actor (tasks too, in a play without a plan). The play stops and asks you; after ten minutes without an answer it goes on with its own choice. Its **Plan** tab shows what the director has settled and how far it has been played.
- **Refresh** brings the characters and the plan back after the page has been reloaded.
- Loading and saving the characters' memories is switched off for now (`src/sim/webworld/src/features.js` says why).
- If you don't like how a play is going, reload it. Every run is different.

### Plays and worlds

Plays are short Python files in `src/plays/`: the characters, their backstories and drives, an opening situation, one sentence on what kind of play it is, and the world they are in. `src/plays/ABetterLife.py` is the fullest example; the fragment below is from `lost`, which has no backstory because its two people do not remember theirs. Worlds are in `src/plays/scenarios/` and give its places, how they lie, and the facts that hold there.

```
S = NarrativeCharacter("Samantha", """Samantha, a healthy, dark-haired young woman in grey hiking pants and a blue pendleton shirt.
You love the outdoors and hiking.
You are intelligent, introspective, philosophical and a bit of a romantic.
You have a uncomfortable history, maybe it is just as well you don't remember it.
You are wary of strangers.""", server_name=server_name)

S.set_drives([
    "solve the mystery of how they ended up in the forest. Find a way back home.",
    "adventure, excitement, and the thrill of the unknown.",
    "love and belonging, including home, acceptance, friendship, trust, intimacy."
])

W = context.Context([S, J],
    """A temperate, mixed forest-open landscape with no buildings, no roads, no other signs of humanity.
    It is a early morning on what seems like it will be a warm, sunny day.
    Two people are standing in the middle of the forest, looking around in confusion.""",
    start_time='2024-06-15T07:00:00',
    scenario_module=forest,
    server_name=server_name)
```

### Tools

All of these read the run trace, written to `~/.local/share/alltheworldaplay/logs/traces/`.

- `tools/smoke_run.py`: run a play headless against a running stack for a set time; reports errors and model-call counts.
- `tools/score_play.py`: a scorecard from a trace, with no model calls.
- `tools/judges.py`: LLM judges over scenes and whole plays.
- `tools/compare_runs.py`, `tools/batch_run.py`: compare runs and conditions, including with features switched off.
- `tools/book.py`: the book of a run, as one HTML file and a PDF.

### Why

- A testbed. For a play to be interesting, its actors have to stay interesting for longer than a chatbot does. That is my test for whether the cognitive side is worth anything.
- Curiosity. Why does a simulated mind do what it does? The UI shows most of an actor's state at any moment (drives, emotions, plans, what it thinks of the others), and you can ask it.
- Writing your own plays and seeing what the cast makes of them.
- It is fun.

This is alpha software from one developer. It is not clone-and-run. If you try it and hit a hardcoded path or a broken play, post an issue and I will work on it. Ideas and PRs are welcome.

[^1]: An Improvisational AI Theater. If the term is someone's trademark, let me know.
