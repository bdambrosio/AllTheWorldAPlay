"""The house planner: the director, the framework of an act, and the playwright, as a Planner (sim/planner.py).

  opening   the director writes tonight's question from the sketch and settles what is so behind it
            (sim/director.py); in a play with W.directed False the characters propose the question and it is merged
  act       what the act is about (act_framework's tagged lines go to the actors), then its scenes, from what
            each lead is privately after and the record of what was played

Moved here from Context as it was, 2026-12-16: every prompt is the same.
"""
from __future__ import annotations

import json
import logging
import re
from typing import List, cast

from sim import director, record, stage, survival, world
from sim.cognitive import drives as drive_model
from sim.cognitive.EmotionalStance import EmotionalStance
from sim.narrativeCharacter import NarrativeCharacter
from sim.planner import Opening, Planner
from sim.screenplay import Screenplay
from sim.trace import trace
from utils import hash_utils, json_reply
from utils.Messages import UserMessage

logger = logging.getLogger('simulation_core')


class HousePlanner(Planner):
    name = 'house'

    async def opening(self):
        W = self.context
        if W.directed:   # the director writes tonight's question from the sketch
            W.standing_question = director.question(W, **self.sketch_for_director())
            if not W.standing_question:
                W.message_queue.put({'name': W.name, 'text': '----- the director could not write a question; the play is played without a director -----'})
        if W.standing_question:   # what each is after is asked of it alone, before every act (settle_pursuit)
            question = Screenplay().set_question(f"{W.standing_question}\n#question {W.standing_question}")
            trace.event('central_question', question=W.standing_question, standing=True)
        else:   # without a director the characters propose the question, and it is merged
            for character in cast(List[NarrativeCharacter], W.actors):
                await character.negotiate_central_narrative(0, W.summarize_scenario(), W.summarize_map())
                W.message_queue.put({'name':character.name, 'text':'character_detail', 'data':character.get_explorer_state()})
            question = await self.merge_central_narratives()
        return self.settle_opening(question)

    async def act(self, number, standing):
        W, self.fault = self.context, ''
        closing = W.screenplay.kind(number) == 'closing'
        focus = await self.generate_act_central_narrative(number)
        if focus is None:
            self.fault = 'what it is about could not be settled'
            return None
        if self.episode_note(closing=closing):   # every act is planned knowing what the episode is for
            focus = f'{focus}\n\n{self.episode_note(closing=closing)}'
        pursuits = [[character, character.pursuit_text()] for character in W.actors]
        return await self.integrate_narratives(number, pursuits, focus, standing.left)

    def settle_opening(self, question):
        """Settle, before the first act, what this playthrough is to settle and what it leaves
        open: an episode. The acts are planned one at a time and nothing said how the play should
        close, so it closed on whatever the last act happened to reach. And a play's largest
        question ('how did we come to be here?') is often one the world holds no answer to: no
        scene can pay it off, so it is named here as left open, for a later episode, instead of
        being promised and dropped. Returns the Opening; its frame is {} when it could not be made."""
        W = self.context
        prompt = [UserMessage(content="""You are planning one episode of an improvised play. An episode settles one thing and leaves one thing open.

<setting>
{{$setting}}
</setting>

<central_question>
{{$central}}
</central_question>

<characters>
{{$characters}}
</characters>

- What the episode settles is the central question, or as much of it as these characters can bring about themselves, here, by what they do to and with each other: something between them, not a single errand. It is shown in an act, not announced.
- Use only what the setting and the characters give you. Invent no object, sound, creature or event.
- """ + survival.PLAN_RULE + """
- What the characters do to settle it must be something this world lets them do: where places are listed below, the actions named at each are what can be done there (a thing can be handed over only if it can first be picked up or carried).
- What it leaves open is a larger question this episode cannot answer (how they came to be here, what this place is, what lies beyond it). It may be touched on; it is not answered, and nobody pretends it has been.
- The last image is what the audience is left looking at: one act or picture that shows what was settled without anyone saying it, with the open question still standing behind it.
- Facts are what lies behind this play: what you, the director, know to be so, so that everything found or said later fits together. Settle two or three, or none if nothing lies behind this play. Each is ONE thing: either a single thing that happened before the play began (who did what, once, where), or a standing condition of this world, said as a condition. Never a habit ("always", "every time", "whenever"), never what anyone will do or feel in the play, never how the play comes out: the acts are the characters' to make. Use only these people, these places and the kinds of thing this world has. A fact names no person who is not listed above, and turns on nothing this world cannot hold or hand over: what can be owned, given or signed over is what the actions listed at the places below allow, whole and as named (a farm, not a part of one). It says nothing of what can or cannot be done from now on. Say who knows each: names from the characters, or nobody. At most one may be what lies behind the open question (it may be a rule of this world rather than an answer): mark it open, and this episode will not reveal it.
{{$past_rule}}
{{$clue_rule}}
{{$existing}}

Respond with these lines only, one sentence each:
#settles what this episode settles
#open what it leaves open
#last the image or act it should end on
#fact <one plain sentence> | known to: <names, or nobody> | open: <yes or no>   (one line for each fact; none if nothing lies behind the play)
{{$past_format}}
{{$clue_format}}
</end>
""")]
        places = stage.gazetteer(W) if survival.config(W) else ''
        clue_rule = ("""- Clues are the one exception to inventing nothing. Name two or three small, ordinary things that will really lie in this world, each at one of the places listed below. Each is a trace of one of your facts, something it would have left behind, and touches the open question without answering it. Draw them from this setting and these people's lives, so that they could belong to no other play. A clue makes the question sharper; it never says who, how or why. Choose places the characters can reach in this episode.

<places>
""" + places + """
</places>""") if places else ''
        clue_format = ("#clue <the thing, by a name of two to four plain words with no comma> | <exact name of a place listed> | <what finding it makes someone wonder> | <if it is a written thing (a note, a letter, a deed, a tally): what it says, in one plain sentence; else leave empty>   (one line for each clue)") if places else ''
        # A person's own past, beside the facts of the plot. (A sketch says 'an uncomfortable history
        # she would rather not talk about' and nothing settled what it was: asked, she could only
        # refuse, in every scene, and nothing of her could ever be found out or told.)
        leads = ', '.join(c.name for c in W.actors)
        past_rule = (f"- Then one thing from the own past of each of: {leads}. A single thing that happened to that person, or that they did, before the play and apart from it: plain and particular (what, where, with whom). Say what happened and stop: not what it made of them. It gives a reason for something their description says of them and contradicts nothing in it. People who are not in the play may be in it, unnamed (a brother, an employer). It is not about the open question and is not one of the facts above; it says nothing of what the person will do in the play: it is theirs to keep back or to tell. Write none for a person whose description says they do not remember their past.") if leads else ''
        past_format = f"#past <name> | <one plain sentence>   (one line for each of: {leads}; none where the description rules it out)" if leads else ''
        standing = bool(W.standing_question)
        kept = Screenplay(act_count=W.screenplay.act_count, standing=standing)   # to read the reply's lines by
        reply = director.settle(W, leads=leads, **self.sketch_for_director()) if standing else None
        if standing and not reply:
            W.message_queue.put({'name': W.name, 'text': '----- the director could not settle what lies behind the play; it is played without -----'})
        if standing:
            self.director_person(director.read_person(reply or ''))
        reply = reply if standing else W.llm.ask({'setting': W.initial_state.strip(), 'central': str(W.central_narrative or ''),
                              'past_rule': past_rule, 'past_format': past_format,
                              # who each is, and what each wants (the facts are about these people: it was given their drives alone)
                              'characters': '\n'.join(f"{c.name}: {' '.join((getattr(c, 'original_character', None) or c.character).split())} Wants: {'; '.join(d.text for d in (c.drives or [])[:3])}"
                                                      for c in W.everyone()),
                              'clue_rule': clue_rule, 'clue_format': clue_format,
                              'existing': (("- The play has already put these in the world. They may serve the episode; do not name another of the same as a clue:\n"
                                            + record.account(W, 'planner', people=[]))
                                           if getattr(W, 'props', None) else '')},
                             prompt, tag='frame_episode', temp=0.4, stops=['</end>'], max_tokens=700) or ''
        reply = reply or ''
        echo = r'^(what (this episode|it) (settles|leaves open)|the image or act it should end on)\s*:?\s*'   # the format line, said back
        frame = {k: re.sub(echo, '', (hash_utils.find(k, reply) or '').strip(), flags=re.I).strip() for k in ('settles', 'open', 'last')}
        frame = {k: (v[0].upper() + v[1:] if v else v) for k, v in frame.items()}
        frame = frame if frame['settles'] and frame['open'] else {}
        if standing:   # nothing is planned to be settled, and nothing is held open: the question stands and the characters answer it
            frame = {'standing': W.standing_question, 'settles': '', 'open': '', 'last': ''}
        clues = []
        for line in re.findall(r'^\s*#clue\s+(.+?)\s*$', reply, re.M):
            fields = [f.strip() for f in line.split('|')]
            if len(fields) >= 3 and fields[0] and fields[1]:
                says = fields[3].strip(' "') if len(fields) > 3 and fields[3].strip(' "').lower() not in ('', 'none', 'empty', '-', 'n/a') else ''
                fixed = len(fields) > 4 and fields[4].strip().lower().startswith('fixed')   # a mark or a part of the place (the director's clues say which)
                looks = fields[5].strip(' ."') if len(fields) > 5 and fields[5].strip(' ."').lower() not in ('', 'none', 'empty', '-', 'n/a') else ''
                clues.append({'thing': fields[0].strip(' ."\''), 'place': fields[1], 'touches': fields[2], **({'says': says} if says else {}),
                              **({'fixed': True} if fixed else {}), **({'looks': looks} if looks else {})})
        people = W.everyone()
        marks = []   # a trace of a fact on a person (director's #mark): put on them with the clues (place_clues)
        for line in re.findall(r'^\s*#mark\s+(.+?)\s*$', reply, re.M):
            fields = [f.strip(' ."\'') for f in line.split('|')]
            who = next((c.name for c in people if len(fields) >= 2 and c.name.lower() == fields[0].lower()), None)
            if who and fields[1] and fields[1].lower() not in ('none', 'empty', '-', 'n/a'):
                marks.append({'who': who, 'looks': fields[1], 'touches': fields[2] if len(fields) > 2 else ''})
        kept.set_facts(reply, [c.name for c in people])
        for c in W.actors:
            kept.set_past(reply, c.name)
        return Opening(question=question, standing=standing, frame=frame, facts=kept.facts, things=clues[:3], marks=marks[:1],
                       acts=W.screenplay.act_count, by=self.name)

    def sketch_for_director(self):
        """The sketch as the director is given it: the setting, the people with what each wants, the places."""
        W = self.context
        people = '\n'.join(f"{c.name}: {' '.join((getattr(c, 'original_character', None) or c.character).split())} Wants: {'; '.join(d.text for d in (c.drives or [])[:3])}"
                           for c in W.everyone())
        places = stage.gazetteer(W) if survival.config(W) else ''
        parts = [rid for rid, _ in stage.uncast_parts(W)]
        if places and parts:   # where the director may put a person of its own
            places += f"\nPlaces with an owner nobody has yet been cast as: {', '.join(parts)}."
        return {'setting': W.initial_state.strip(), 'people': people, 'places': places or 'No places are listed.'}

    def director_person(self, person):
        """Bring the director's person who knows a part into the play: cast at the place named, as
        its owner where the place has an owner's part, with a description and wants, played like
        any supporting actor. Nothing says what they will tell. Returns the character, or None."""
        W = self.context
        if not person:
            return None
        anchor = stage.here(W.actors[0]) if W.actors else None
        spot = stage.resolve(W, person['place'], anchor) if anchor is not None else None
        res = world.place(W, spot[1]) if spot else None
        if res is None:
            trace.event('director_person_dropped', **person)
            return None
        # someone the sketch already has in the play (a lead's client) keeps what the sketch says of
        # them and is known to the cast as before: only a person new to the play is a stranger to
        # it. (The director named Hu's client of ten years as its person, and from then on Hu
        # did not know his name: he was 'sir', and 'the man at the desk'.)
        already = any(c.name.lower() == str(person['name']).strip().lower() for c in W.everyone())
        try:
            who = W.cast_part(person['name'], f"{person['name']}, {person['description']}", place=spot[1], wants=() if already else person['wants'],
                                 owns=isinstance(res.owner, stage.Part), unknown=not already)
        except Exception as e:
            trace.event('director_person_dropped', error=f'{type(e).__name__}: {e}', **person)
            return None
        trace.event('director_person', name=who.name, place=spot[1], wants=person['wants'])
        return who

    async def merge_central_narratives(self):
        """Merge the central narratives of all characters into a single central narrative"""
        W = self.context
        prompt = [UserMessage(content="""You are a skilled playwright and narrative integrator.
You are given a list of central narratives for a play, one from each of the characters in the play. 
These narratives were created by each character independently, negotiating with the others.
You are integrating multiple character-negotiated dramatic proposals into a single, cohesive central dramatic question that will drive the play.
The dramatic question usually revolves around how one or more characters will resolve a conflict, either internal (among conflicting drives or desires) or external (between or among characters).
Rarely, conflict can be achieved through compromise. More often, it must be resolved through making a choice between starkly defined alternatives and living with the resulting gains and losses. 
In integrating character-proposed narratives, you may have to choose among conflicting proposals about the central dramatic question. 
It is your job to decide which conflict or question is primary for the play.
It is NOT your job to decide now how that conflict will be resolved. That will emerge from the play.


## Character Proposals
{{$character_central_narratives}}

## Cast & Context
**Characters:** {{$character_names_and_brief_descriptions}}
**Setting:** {{$setting}}
**What each character wants, most pressing first (from the play as written):**
{{$drives}}
## Integration Task
Create a unified central dramatic question that:
1. **Synthesizes character interests** - Incorporates core elements from multiple proposals. The question is larger than staying alive: it gives a place to what each character most wants (a mystery to solve, a person to win or to keep at a distance, something hidden). Survival is the pressure on the question, not the question.
2. **Assigns clear dramatic roles** - Each character has a specific function in the conflict
4. **Has binary resolution potential** - Can succeed or fail clearly
5. **Creates character interdependence** - No one can resolve it alone

## Output elements
1. Central Dramatic Question: [One clear concise sentence framing the core conflict]
2. Stakes: [What happens if this question isn't resolved - consequences that matter to all. Be terse, no more than 10 words.]
3. Character Roles: [for each character, what is their role in the conflict? Protagonist/Antagonist/Catalyst/Obstacle - with 4-6 word description]
4. Dramatic Tension Sources: [The main opposing forces. Be terse, no more than 8 words.]
5. Success Scenario: [Brief description of what "winning" looks like. Be terse, no more than 8 words.]
6. Failure Scenario: [Brief description of what "losing" looks like. Be terse, no more than 8 words.] 

## Output Format

*Write your response as one paragraph totalling no more than 100 words, with no introductory text, code fences or markdown formatting.

After the paragraph, repeat its elements on lines of their own, exactly in this form, one #role line for each character:
#question <the Central Dramatic Question>
#stakes <the Stakes>
#tension <the Dramatic Tension Sources>
#role <character name>: <that character's role>
#success <the Success Scenario>
#failure <the Failure Scenario>

What unified central dramatic question emerges from these proposals?         
                              """)]
        drives = '\n'.join(f"{c.name}: " + ' / '.join(d.text.strip() for d in c.drives) for c in W.actors if getattr(c, 'drives', None))
        bindings = {"character_central_narratives": '\n'.join([f'{character.name}: {character.current_proposal.to_string() if character.current_proposal else ""}' for character in cast(List[NarrativeCharacter], W.actors)]),
                    "character_names_and_brief_descriptions": '\n'.join([f'{character.name}: {character.character}' for character in cast(List[NarrativeCharacter], W.actors)]),
                    "setting": W.current_state, "drives": drives or 'not given'}
        response = W.llm.ask(bindings, prompt, max_tokens=480, stops=['</end>'], tag='merge_central_narratives')
        if response:
            # the paragraph for the planning prompts and the audience; its elements, taken from
            # the tagged lines, for each actor's notes (Screenplay.story_for)
            W.screenplay.set_question(response)
            trace.event('central_question', **{k: v for k, v in W.screenplay.question.items() if k != 'text'})
        return dict(W.screenplay.question)

    def episode_note(self, closing=False):
        """The episode's frame as a note for whoever plans an act; '' when there is none."""
        W = self.context
        frame = getattr(W, 'episode', None) or {}
        if not frame:
            return ''
        if frame.get('standing'):
            known = getattr(W.screenplay, 'known', None) or {}
            so_far = ('\nWhat each has come to so far, of what lies behind it: ' + ' '.join(f'{n}: {k}' for n, k in known.items())) if known else ''
            if closing:
                return (f"This is the last act. The play stands on this question: {frame['standing']} "
                        "Show where these people now are with it, in what they do: what they have found out and what each has chosen, as far as they have. "
                        "Settle nothing for them that they have not settled themselves; it may end with part of it still not found. Nobody sums it up." + so_far)
            return (f"The play stands on this question tonight: {frame['standing']} "
                    "What is so behind it is there to be found; what these people do about it is theirs. "
                    "They come to it by their own doing (a place gone to, a thing found, a person met). "
                    "Plan no scene that answers the question for anyone, and no ending that has a person choose what to do about it: a scene may bring someone to a choice and stop there."
                    + so_far
                    + (f"\n{W.screenplay.clue_note(now=lambda c: survival.whereabouts_of(W, c['thing']))}" if W.screenplay.clues else '')
                    + (f"\n{W.screenplay.thread_note()}" if W.screenplay.threads else '')
                    + (f"\nWhere the play's things are now, and what its written things say (the characters know that only once read or told):\n{things}"
                       if (things := record.account(W, 'planner')) else ''))
        if closing:
            return (f"This is the last act of the episode. It closes what the episode set out to settle: {frame['settles']} "
                    f"Show it settled in what the characters do; nobody says it. "
                    f"It leaves standing what the episode cannot answer: {frame['open']} Do not answer it, and do not have anyone sum it up. "
                    + (f"End on this, or something as quiet: {frame['last']}" if frame.get('last') else ''))
        return (f"This episode is to settle: {frame['settles']} Each act should bring that nearer or put it in doubt. "
                f"It leaves open: {frame['open']} That may be touched on, never answered in this episode."
                + (f"\n{W.screenplay.clue_note(now=lambda c: survival.whereabouts_of(W, c['thing']))}" if W.screenplay.clues else '')
                + (f"\n{W.screenplay.thread_note()}" if W.screenplay.threads else '')
                + (f"\nWhere the play's things are now, and what its written things say (the characters know that only once read or told):\n{things}"
                   if (things := record.account(W, 'planner')) else ''))

    async def generate_act_central_narrative(self, act_number ):
        W = self.context
        if W.embedding_model is None:
            from utils.embedding_model import get_embedding_model
            W.embedding_model = get_embedding_model()
        """Generate a central narrative for the act"""
        prompt = [UserMessage(content="""You are creating a focused dramatic framework for Act {{$act_number}} based on the overall central narrative and what each character is after.

## Overall Central Narrative
{{$play_level_central_narrative}}
                              
## What has happened in the acts already played
{{$previous_scenes_summary}}

## Act {{$act_number}}

## What each character is privately after (each knows only its own)
{{$character_act_plans}}

## Actor narratives
{{$actor_narratives}}

## Current Situation
{{$current_situation}}
{{$facts}}
{{$matters}}
## Task
Generate an act-specific central narrative that:
1. **Focuses the overall question** - Narrows the play-level dramatic question to the part of it THIS act puts
2. **Goes on from the acts before** - from where the story now stands
3. **Creates scene-plannable conflict** - Gives characters specific dramatic targets for individual scenes
4. **Maintains character agency** - Respects what each character is after, and does not decide whether they get it
5. **Puts what is due** - the matters due in this act are put to these people, as open matters; those not yet open are only prepared

## Act-Specific Guidelines
{{$act_specific_guidelines}}

## Output Format
A paragraph or two including the following elements:
1. Central Focus: [One terse (10-12 words) sentence stating what specific aspect of the overall question this act addresses]
2. Stakes: [What these people stand to gain or lose here, as all of them could see it (8-10 words)]
3. Act-Specific Character Roles: [for each character]
    - {character_name}: [How their overall role manifests specifically in this act - (5-6 words each) what they bring to it]
4. Required Scene Types: [for each scene type]
    - {scene_type_name}: [a confrontation, a forced choice, a shared job, a lull after pressure, a confession, play: not every scene presses] plus short description of scene focus (4-5 words)
5. What it puts: [each matter due in this act, as an open matter: 'whether ...' or 'what ...']
6. What it prepares: [for each matter not yet open, the trace or the silence of it that shows here; none of them is explained]
7. Change: [for each character] What the act puts to the test in this person, not in the plot: what they hold to as it opens (a belief about themselves or the other, a guard they keep up, a habit of their nature), what the act presses them to give up or to risk, and what giving it up would cost them. Whether they give it up is not decided here: they may hold to it, and be the harder for it. It goes on from where the acts already played left them, and would be seen in something told that exposes them, a position given up or defended, a way out let go or taken. Never a feeling or a trust merely declared, and never a physical act this world has no action for. (20-25 words each)

Your response should be consistent with the play-level central narrative and the previous acts.

Generate the act-specific framework that will guide scene-level planning.

Every character is told the Central Focus and the Stakes, so those two hold nothing that one of them is privately after or keeps back. A character is told its own role and no other's.

After the framework, repeat four of its elements on lines of their own, exactly in this form, one #role line and one #change line for each character:
#focus <the Central Focus>
#stakes <the Stakes>
#role <character name>: <that character's role in this act>
#change <character name>: <as the act opens holds to ...; is pressed to ...; it would cost ...>
""")]
        # (each character's narrative summary was reset to empty here every act, erasing the
        # record of what had actually happened before the plans that use it)

        # by what the act is for, not by its number: a play may plan two acts or five
        act_guidance = {
            'opening': "MEET - the people, the place and what each is like with the others; plant what is to come. Only small matters are settled.",
            'middle': "DEEPEN - what is open presses on them harder; what is due in this act is put to them.",
            'resolving': "PUT the question - what has been kept for last is put to them, and it falls as they make it fall.",
            'closing': "AFTER - the question has been put and has fallen. How they stand now. No new conflict." + (' ' + self.episode_note(closing=True) if self.episode_note(closing=True) else ''),
        }
        character_act_plans = []
        for character in cast(List[NarrativeCharacter], W.actors):
            character_act_plans.append(f'{character.name}:\n{character.pursuit_text()}')

        response = W.llm.ask({"play_level_central_narrative": W.central_narrative, 
                                 "act_number": act_number,
                                 "character_act_plans": '\n'.join(character_act_plans), 
                                 "previous_scenes_summary": W.screenplay.so_far() or 'None: this is the first act.',   # what happened, not what was planned
                                 "actor_narratives": '\n'.join([f'{character.name}: \n{character.narrative.get_summary()}\n' for character in cast(List[NarrativeCharacter], W.actors)]), 
                                 "act_specific_guidelines": act_guidance[W.screenplay.kind(act_number)],
                                 "current_situation": W.current_state,
                                 "matters": W.screenplay.matters_note(),
                                 # each person's own past is here: a change in a person has somewhere to come from
                                 "facts": f"\n## What lies behind the play\n{W.screenplay.facts_note(pasts=True)}\n" if W.screenplay.facts_note(pasts=True) else ''},
                                 prompt, max_tokens=600, stops=['</end>'], tag='act_central_narrative')
        if response:
            # the tagged lines are what an actor is given (Character.act_direction): the act's focus
            # and stakes and its own role, not the others' roles or the scenes still to come
            find = lambda tag: (hash_utils.find(tag, response) or '').strip()
            focus = {'focus': find('focus'), 'stakes': find('stakes'),
                         'roles': {n.strip().strip('*'): r.strip() for n, r in re.findall(r'^\s*#role\s+([^:\n]+):\s*(.+)$', response, re.M)},
                         # the change planned in each person: for whoever plans the act's scenes (it is in the
                         # framework), never for the actor, who would play its end at once
                         'changes': {n.strip().strip('*'): r.strip() for n, r in re.findall(r'^\s*#change\s+([^:\n]+):\s*(.+)$', response, re.M)}}
            framework = re.sub(r'^\s*#(focus|stakes|role|change)\b.*$', '', response, flags=re.M).strip()
            W.take_focus(focus, framework)   # shown while the act's scenes are being written
            trace.event('act_changes', changes=focus['changes'])
        return W.act_central_narrative or None

    ASKING = """At least one scene of the act turns on something one character asks of another, or sets out to do, that the other has a reason of its own to refuse: going along would cost the other something it is after. The set-up makes the asking come up, the two goals pull opposite ways, and the act can go on from a refusal as well as from consent. Whether they go on together, where nothing stands against it, is not such a matter.
"""

    async def integrate_narratives(self, act_number, character_narrative_blocks, act_central_narrative, previous_act_post_state):
        """The playwright writes an act, from what each character is privately after and from all that is so.
        character_narrative_blocks: [[character, its pursuit as text (NarrativeCharacter.settle_pursuit)]]
        """
        W = self.context
        character_plans = '\n\n'.join(f'{character.name}:\n{pursuit}' for character, pursuit in character_narrative_blocks)
        kind = W.screenplay.kind(act_number)   # opening, middle, resolving or closing: what the act is for

        character_backgrounds = []
        for character in cast(List[NarrativeCharacter], W.actors):
            drives = 'Drives, most pressing first:\n' + drive_model.drive_lines(character)
            narrative = character.narrative.get_summary('medium')
            surroundings = character.look_percept
            memories = character.lived(8)
            emotionalState = EmotionalStance.for_character(character)        
            emotional_stance = emotionalState.to_definition()
            character_backgrounds.append(f'{character.name}\n{drives}\n{narrative}\n{surroundings}\n{memories}\n{emotional_stance}\n')
        character_backgrounds = '\n'.join(character_backgrounds)

        prompt = [UserMessage(content="""You are the playwright of an improvised play, writing its next act.
You are given what each character is privately after. Each decided it alone, from its own view, and none knows another's.
There are two things in a play: what these people face together, which is the act's central narrative, and what each is after alone, which is that person's own thread. The first is yours to carry forward. The threads are theirs. Your job is to write a few scenes whose places, times and pressures put the common matter in front of these people in such a way that what each is after is tested by it, and by the others.

#Act Directives
{{$act_directives}}
##

#Act Central Narrative
{{$act_central_narrative}}
##

Most critically, this act is written from where the play actually stands.
#What has happened in the acts already played (the record of events, not what was planned)
{{$previous_acts}}
##

#How the previous act left things
{{$previous_act_post_state}}
##
{{$facts}}
{{$matters}}
What has been played stays played: a thing handed over, found, told or admitted is not handed over, found, told or admitted again, and a secret that has come out is no longer a secret. The act goes on from there.

An act is a JSON object containing a sequence of scenes (think of a play).
Keep the number of scenes to the least that the directives above allow.
Do not settle, merge, soften or bring into the open what the characters are privately after. Where two of them pull against each other, put them where both cannot have their way, and leave it to them. Nothing requires them to agree, or to confide.
{{$asking}}A character's goal in a scene comes from its own pursuit as it bears on that scene, so the goals of two characters are seldom the same goal. It holds nothing the character does not know.
Every character is shown the title, the set-up and what a scene is to settle, so these say only what all of them could see or know: never what one of them is privately after or keeps back.
The act goes on from how the previous act left things.
{{$scene_rules}}

#Places
{{$places}}
##

What each character is privately after, in its own words:
{{$plans}}

In the performance it is currently {{$time}}. Use this information to generate a time-appropriate sequence of scenes for the act.
The following additional information about the state of the performance will be useful in writing it.

{{$backgrounds}}

{{$plan_rule}}

Respond with the act as one JSON object.

An Act is a single JSON document that outlines the play's plan for this act
###  Structure
Return exactly one JSON object with these keys:

- "act_number" (int: {{$act_number}})  
- "act_title"   (string)  
- "act_description" (string, short description of the act, what these people do in it, as anyone watching could tell it)
- "act_goals" {"primary": "primary goal", "secondary": "secondary goal"}
- "act_pre_state": (string, description of the situation / goals / tensions before the act starts. Must be concrete and specific. e.g., 'I am pregnant', not 'there is a secret.')
- "act_post_state": (string, what the act is to settle, never how it is settled: one or two matters open as the act begins, written as 'Whether ...' or 'What ...', which its scenes put. Give no answer; the acts after it are written from how it fell)
- "tension_points": [
    {"characters": ["<Name>", ...], "issue": (string, concise description of the issue), "resolution_requirement": (string, "partial" / "complete")}
    ...
  ]
- "scenes"      (array) 

Each **scene** object must have:
{ "scene_number": int, // sequential within the play 
 "scene_title": string, // concise descriptor 
 {{$location_field}}
 "time": YYYY-MM-DDTHH:MM:SS, // the start time of the scene, in ISO 8601 format
 "duration": mm, // the duration of the scene, in minutes
 "characters": { "<Name>": { "goal": "<one line: what this character wants out of the scene. The want only: not the steps, the words or the memories used to get it, which are the actor's>" }, … }, 
 "action_order": [ "<Name>", … ], // each name occurrence is a 'beat' in the scene lead by the named character. list only characters present in the scene 'characters' list.
 "pre_narrative": "Short prose (≤20 words) describing the immediate setup & stakes for the actors. Must be concrete and specific. e.g., 'Developers are funding the project', not 'there is a secret.'", 
 "post_narrative": "Short prose (≤20 words): what the scene is to settle, never how it is settled: one or two matters that are open between the characters as it begins, written as 'Whether ...' or 'What ...' ('Whether Mara lets them shelter at the hut, and on what terms'), so that either answer could be seen or heard on stage. Give neither answer: which way it falls, who gives way, who speaks or acts first, who stays and who goes are the actors' to play, and the scenes after it are fitted to how it fell. A matter is something they are at odds over or do not yet know, not a detail of how it might be done. Not how anyone feels; not what the weather, an animal or a danger does. Where the act's framework names a change in a person, the matter of one scene is the test of it: whether that person does what they would not have done as the act opened." 
 // OPTIONAL: 
 "task_budget": 3 (integer) – the total number of tasks (aka beats) for this scene. set this to the number of characters in the action_order to avoid rambling or repetition. 
 }

Never break JSON validity.  Ensure the returned form is parseable by the json.loads function.
Keep the JSON human-readable (indent 2 spaces).

Return **only** the JSON.  No commentary, no code fences.
{{$rejected}}
End your response with </end>
""")]

        central_dramatic_question = W.central_narrative
        act_directives = ""
        if kind == 'opening':
            act_directives = f"""
In writing this act:
    1. This act should be short and to the point. Your target is 3 scenes maximum.
    2. Scene times run forward from the current time.
    3. Let us meet these people in what they do, and prepare what the later acts need: show the traces and the silences of the matters not yet open, and settle only small ones.
    4. The play's question is this, and the opening act does not put it: {central_dramatic_question}
    5. Act post-state names what the act is to settle, never how, and it is small: what these people find out about each other, or agree on or refuse, before they can go on.
    6. The act's matters are concrete (a thing known, agreed, refused, taken or left), not moods; settled either way, things stand differently than at the act pre-state.
 """
        elif kind == 'middle':
            act_directives = f"""
In writing this act:
    1. The play's question is: {central_dramatic_question}. Your target is 4 scenes maximum.
    2. Put what is due in this act, each in one scene. What is open may be gone into; what is not yet open shows only as a trace or a silence.
    3. Where what two characters are after meets over one thing or one answer, that is one scene.
    4. Each scene's matter is a new problem or a thing newly at stake, not the same matter put again.
    5. Scenes that press are parted by one that does not.
    6. Act post-state names what the act is to settle, never how: which obstacle is met or not, what is found out or stays hidden, what they are driven to consider.
"""
        elif kind == 'resolving':
            act_directives = f""" 
In writing this act:
    1. Directly answer the central dramatic question: {central_dramatic_question}. The answer is not yours to choose: it is what the characters do when the act's matters are put to them, so write the scenes to bring the question to a head, and no further.
    2. No scene should avoid engaging with the question. Your target is 3 scenes maximum.
    3. Where what two characters are after meets over one thing or one answer, that is one scene.
    4. Sequence scenes for maximum tension (alternate tension/relief beats)
    5. Create response opportunities (e.g., Character A's revelation triggers Character B's confrontation)
    6. Add bridging scenes where character proposals create gaps, but only when essential.
    7. Act post-state is the central dramatic question itself, put as the matter this act settles. Do not state YES or NO or what the outcome is: that is what the act is played to find out.
    8. The final scene's post-narrative is the matter whose settling answers the question, and it is concrete: whether they leave the forest together, not whether they find peace.
    9. Every scene's matter bears on the central question: whichever way it falls, the question is nearer its answer.

"""
        else:   # the closing act
            act_directives = f""" 
In writing this act:
    1. Show the immediate aftermath and consequences of how the last act left: {central_dramatic_question}
    2. Maximum of 2 scenes - focus on essential closure only, avoid extended exploration.
    3. Where what two characters are after meets over one thing or one answer, that is one scene.
    4. First scene should show the immediate practical consequences of the resolution (what changes in their situation).
    5. Second scene (if needed) should show the emotional/relational aftermath (how characters have transformed).
    6. No new conflicts or dramatic questions - only reveal the implications of what was already resolved.
    7. Act post-state names what is still to be settled between these people now that the question is answered: how they stand with each other, what each keeps or gives up.
    8. The final scene's matter is small and closing: what each takes away from this, or leaves behind.
    9. Avoid ambiguity about outcomes - the coda confirms and completes the resolution..
"""

        bindings = {"time": W.simulation_time.isoformat(), "act_number": act_number,
                                 "plans": character_plans, 
                                 "backgrounds": character_backgrounds, 
                                 "act_central_narrative": act_central_narrative, 
                                 "central_dramatic_question": W.central_narrative,
                                 "act_directives": act_directives,
                                 "matters": W.screenplay.matters_note(pasts=False), "asking": self.ASKING if kind in ('middle', 'resolving') else '',
                                 "location_field": stage.LOCATION_FIELD, "scene_rules": stage.SCENE_RULES,
                                 "places": stage.ground(W),
                                 "previous_act_post_state": previous_act_post_state or 'This is the first act: nothing has been played yet.',
                                 "previous_acts": W.screenplay.so_far() or 'None: this is the first act.',
                                 "facts": ((W.screenplay.facts_note() + "\nWhere this world's danger is brought on, bring it on where it presses one of these toward the open.\n")
                                           if W.screenplay.facts_note() else ''),
                                 "plan_rule": survival.PLAN_RULE if survival.config(W) else '', "rejected": ''}
        # The act that is performed is held to the same form as a character's draft of one
        # (validate_narrative_act); it had been checked for its dates alone, and a scene with
        # no speaking order or no cast reached the scene loop. One more try with the reason.
        self.fault = ''
        for attempt in range(2):
            response = W.llm.ask(bindings, prompt, max_tokens=4000, stops=['</end>'], tag='integrate_narratives')
            if not response:
                self.fault = 'the playwright gave no answer'
                continue
            response = response.replace("```json", "").replace("```", "").strip()
            try:
                act = json_reply.parse(response)   # tolerant of text after the JSON
                if not isinstance(act, dict):
                    act = json.loads(response)
            except Exception as e:
                print(f'Error parsing integrated act: {e}')
                act = W.repair_json(response, e)
            if isinstance(act, dict) and isinstance(act.get('acts'), list) and act['acts']:
                act = act['acts'][0]   # 'a sequence of acts' was asked for in one place: take the act
            if isinstance(act, dict) and not isinstance(act.get('act_number'), int):
                act['act_number'] = act_number
            valid, result = W.validate_narrative_act(act, require_scenes=True) if isinstance(act, dict) else (False, 'not a JSON object')
            if valid:
                W.validate_dates_in_plan(result)
                logger.info(f'Integrated act: {W.reserialize_act_times(result)}')
                return result
            self.fault = str(result)
            trace.event('act_refused', act=act_number, reason=self.fault, attempt=attempt + 1)
            bindings['rejected'] = f"\nYour last answer could not be used: {self.fault}. Return the whole act again, corrected.\n"
        return None
