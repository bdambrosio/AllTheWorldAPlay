from __future__ import annotations
import sim.survival as survival
from sim.cognitive import drives
import sim.stage as stage
import sim.record as record
from sim.trace import trace
import asyncio
import copy
from datetime import datetime
import logging
from typing import Optional, Dict, List, Any
import os, sys, re, traceback, requests, json

from sim.character_dataclasses import Act, Goal, Task, CentralNarrative, datetime_handler
from sim.cognitive.EmotionalStance import EmotionalStance
from utils.Messages import UserMessage
from utils import hash_utils, json_reply
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from enum import Enum
from typing import TYPE_CHECKING
from sim.prompt import ask as default_ask
from sim.agh import Character

if TYPE_CHECKING:
    from sim.memory.core import NarrativeSummary

logger = logging.getLogger('simulation_core')

# What each kind of act is for (sim/screenplay.py KINDS), for whoever drafts one. They were all
# shown for every act, numbered 1 to 4, whichever act was being written.
ACT_KIND_WORDS = {'opening': 'the opening act', 'middle': 'a middle act', 'resolving': 'the act that resolves the question', 'closing': 'the closing act, after the question is settled'}


class NarrativeCharacter(Character):
    def __init__(self, name, character_description= '', reference_description='', init_x=None, init_y=None, server_name='local'):
        super().__init__(name, character_description, reference_description=reference_description, init_x=init_x, init_y=init_y, server_name=server_name)
        # Narrative files
        self.play_file = None 
        self.map_file = None
        self.play_file_content = None
        self.map_file_content = None
        # Narrative
        self.pursuit = {}   # what this character is privately after (settle_pursuit): its own, and no other character's prompt has it
        self.current_act = None
        self.current_scene = None
        print(f'{self.name}: {self.__class__.__name__}')
        self.previous_proposal = None
        self.current_proposal = None
        self.round_number = 0 # central narrative negotiation round number
        self.central_narrative = None

    def validate_scene_time(self, scene) -> Optional[datetime]:
        """
        Validate and parse the scene time from ISO 8601 format.
        Returns a datetime object if valid, None if invalid or missing.
        """
        time_str = scene.get('time')
        if not time_str:
            return self.context.simulation_time
        time_str = time_str.strip().replace('x', '0')
        time_str = time_str.replace('00T', '01T') # make sure day is not 00
        try:
            # Parse ISO 8601 format
            scene_time = datetime.fromisoformat(time_str)
            return scene_time
        except (ValueError, TypeError):
            # Handle invalid format or type
            return self.context.simulation_time



    def reserialize_narrative_json(self, json_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validates the narrative JSON structure and returns (is_valid, error_message)
        """
        # Check top-level structure
        if not isinstance(json_data, dict):
            return False, "Root must be a JSON object"
        reserialized = copy.deepcopy(json_data)
        for act in reserialized["acts"]:
            if "scenes" not in act or not isinstance(act["scenes"], list):
                continue
            for scene in act["scenes"]:
                if isinstance(scene["time"], datetime):
                    scene["time"] = scene["time"].isoformat()
                elif isinstance(scene["time"], str):
                    scene["time"] = datetime.fromisoformat(scene["time"])
                else:
                    print(f'Invalid time format in scene {scene["scene_number"]}: {scene["time"]}')
                    scene["time"] = self.context.simulation_time
        return reserialized
    
    async def introduce_myself(self, play_file_content, map_file_content=None):

        system_prompt = """Imagine you are addressing the audience of a play. 
Create a short introduction (no more than 60 tokens) to your character, including your name, terse description, role in the play, drives, and most important relationships with other characters. 
Leave some mystery. This should be in the first person, you will speak to the audience.
{{$strangers}}
For example:
#####
Hi, I'm Maya, a brilliant artist. I live in a small coastal town with my partner Elijah.
But things may be changing....
#####
"""

        mission = """The overall cast of characters and setting are given below in Play.py and Map.py.

<Scenario>
{{$scenario}}
</Scenario>

<Map>
{{$map}}
</Map>


## 1.  INPUT FILES

You have been provided two Python source files above.

▶ play.py  
    • Contains Character declarations
    • At the end, a Context is defined:  
      `context.Context([CharA, CharB, ...], "world-blurb", scenario_module=<map>)`  

▶ map.py  
    • Defines Enum classes for terrain, infrastructure, resource, and property types.  
    • Contains `resource_rules`, `terrain_rules`, etc.  (You may cite these names when choosing locations.)

    After processing the above files and in light of the following information, generate a medium-term narrative arc for yourself.

"""
                            
        suffix="""
Respond only with your introduction.
Do not include any other explanatory, discursive, or formatting text.
End your response with </end>
"""

        introduction = default_ask(self, view='playwright', system_prompt=system_prompt, prefix = mission, suffix = suffix,
                                addl_bindings={"scenario": play_file_content, 
                                 "map": map_file_content if map_file_content else '',
                                 # a stranger is not named to the audience by someone who has not met them
                                 "strangers": (f"You have not met {', '.join(sorted(self.unknown_names))} and do not know their name: speak of a stranger, never by name."
                                               if getattr(self, 'unknown_names', None) else ''),
                                 "name": self.name,
                                 "start_time": self.context.simulation_time.isoformat()},
                                 max_tokens=200, tag='NarrativeCharacter.introduction')
        if introduction:
            self.context.message_queue.put({'name':self.name, 'text':introduction+'\n'})
            await asyncio.sleep(0)
    


    PURSUIT_TAGS = ('after', 'why', 'still', 'from_them', 'way', 'would', 'wont', 'hide', 'notice', 'turn')
    PURSUIT = """You are {name}. This is your life, not a story you are telling. Nobody else will read what you write here.

Who you are:
{who}

What drives you, most pressing first:
{drives}

Where you are:
{place}

The others this concerns, wherever each of them is now:
{others}

What you have lived through here, as you saw and heard it:
{lived}
{before}
Decide what you are after now, for yourself. Not what all of you need, and not what anyone in your place would want: those take care of themselves. What would you, with this nature and this past, be quietly trying to get, find out, prove, protect or avoid, with these people here? It should be something that shows in what you do, that can go well or badly, and that you would have a reason not to say aloud. You may be wrong about yourself, and about them.

Keep to what you know. You may guess about the place and about the others, as a guess. Add nothing to your past and nothing to the world.

Answer in these lines only, each in your own voice, in a sentence or two, and leave none out:
#after what you are after, in plain words
#why why it matters to you, of all people
#still what you will still want here once you are sure of the others, whichever way that falls
#from_them what you want from another person here, or want them not to do
#way how you go about getting what you want from people, as you actually do it
#would what you would do for this that you would rather not be seen doing
#wont what you will not do, even if it costs you this
#hide what you would rather keep to yourself here, and what telling it would cost you
#notice what you catch that others miss, and what you tend to miss
#turn what could make you give this up or want something else
</end>"""

    def settle_pursuit(self, number):
        """What this character is privately after as an act is about to be planned, decided by the character from
        what it alone knows: not the play's question, what lies behind it, or anything another keeps to itself.
        Asked again before every act, with what it was after before. (Each character used to plan the whole play
        and then redraft each act, from the same question and the same advice: the two plans were one plan, on
        every model tried, 2026-12-15.)"""
        unknown = set(getattr(self, 'unknown_names', None) or ())
        others = [c for c in self.context.actors if c is not self]
        others = '\n'.join(f"- {'a stranger, whose name you do not know' if c.name in unknown else c.name}: {stage.ensure_looks(c) or 'in plain sight'}" for c in others) or '- nobody'
        before = '' if not self.pursuit else ("\nWhat you were after until now:\n" + self.pursuit_text()
            + "\n\nHold to it, change it, or let it go, as what you have lived through since would make you. If it has been got, lost or told, say what you are after instead.\n")
        prompt = self.PURSUIT.format(name=self.name, who=self.get_character_description(), drives=drives.drive_lines(self),
                                     place=record.seen_by(self), others=others,
                                     lived=self.lived(30) or 'Nothing yet: it is only beginning.', before=before)
        for name in unknown:   # the world's account names everyone; this character has not heard the name
            prompt = re.sub(rf'\b{re.escape(name)}\b', 'the stranger', prompt)
        for attempt in range(2):
            reply = self.context.llm.ask({}, [UserMessage(content=prompt)], tag='NarrativeCharacter.write_narrative', temp=0.7, stops=['</end>'], max_tokens=1200) or ''
            found = {t: ' '.join(m.group(1).split()) for t in self.PURSUIT_TAGS
                     for m in [re.search(rf'^\s*#{t}\s+(.+?)(?=^\s*#|\Z)', reply, re.M | re.S)] if m}
            if found.get('after'):
                self.pursuit = found
                break
        trace.event('pursuit', character=self.name, act=number, pursuit=dict(self.pursuit), kept=not found.get('after'), missing=[t for t in self.PURSUIT_TAGS if t not in found])
        return self.pursuit

    PURSUIT_WORDS = {'after': 'After', 'why': 'Why', 'still': 'Will still want, once sure of the others', 'from_them': 'Wants from another here',
                     'way': 'How they go about it', 'would': 'Would do, and not be seen doing', 'wont': 'Will not do', 'hide': 'Would rather keep to themselves, and what telling it would cost',
                     'notice': 'Catches, and misses', 'turn': 'What could change it'}

    def pursuit_text(self):
        return '\n'.join(f"- {self.PURSUIT_WORDS[t]}: {self.pursuit[t]}" for t in self.PURSUIT_TAGS if self.pursuit.get(t))

    ASIDE = """You are {name}, a character in an improvised play. The play has stopped for you alone: someone who watches it, who is in none of it, has a question for you. No one in the play hears the question or your answer, and you will not remember being asked.

Who you are:
{who}

What drives you, most pressing first:
{drives}

What you are privately after:
{pursuit}

How you feel: {feeling}

Where things stand, as you know it:
{now}

What you have lived through here, as you saw and heard it:
{lived}

The talk in your hearing, the latest last:
{talk}

How you see the others:
{others}
{before}
The question: {question}

- Answer as yourself, in your own way of talking, and answer what is asked. To this listener you have no reason to hide anything: where you are asked why, give the real reason, also one you would admit to nobody in the play.
- Say only what is given above, or what you make of it. Where it does not say, you do not know: say so, and make up nothing about the place, what has happened or your own life.
- One to four sentences, only what is heard.

Reply with your words and nothing else."""

    def answer_viewer(self, question):
        """The answer to a question from someone who watches the play. It is outside the play: it reads what the
        character is, wants and knows, and changes nothing that the play, its record or any other prompt reads.
        The questions so far are kept only here, for the next one."""
        asked = self.__dict__.setdefault('_asides', [])
        known = [m for m in self.actor_models.known_actors.values() if m.name != 'Viewer']
        prompt = self.ASIDE.format(
            name=self.name, who=self.get_character_description(), drives=drives.drive_lines(self),
            pursuit=self.pursuit_text() or 'Nothing settled yet.', feeling=self.emotionalStance.to_string() if getattr(self, 'emotionalStance', None) else 'calm',
            now=record.seen_by(self), lived=self.lived(30) or 'Nothing yet: it is only beginning.',
            talk='\n'.join((self.context.talk_heard(self) or '').splitlines()[-20:]) or 'Nothing yet.',
            others='\n'.join(f'- {m.name}: {m.relationship or "nothing yet"}' for m in known) or '- nobody',
            before=('\nWhat you have already been asked, and said:\n' + '\n'.join(f'{q}\n{self.name}: {a}' for q, a in asked[-6:]) + '\n') if asked else '',
            question=question)
        for name in (getattr(self, 'unknown_names', None) or ()):   # a name it has not heard is not its to use
            prompt = re.sub(rf'\b{re.escape(name)}\b', 'the stranger', prompt)
        answer = (self.llm.ask({}, [UserMessage(content=prompt)], tag='viewer_chat', temp=0.7, stops=['</end>'], max_tokens=400) or '').strip()
        if answer:
            asked.append((question, answer))
        return answer

    LEANING = """You are {name}. This is your life, not a story you are telling. You have a moment to yourself before whatever comes next. Nobody else will hear this.

Who you are:
{who}

What drives you, most pressing first:
{drives}

What you are privately after:
{pursuit}

How you feel: {feeling}

Where things stand, as you know it:
{now}

What you have lived through here, as you saw and heard it:
{lived}

How you see the others:
{others}

What are you inclined to do next? Say what you would want to do, bring up or find out, and with whom; and what you would put off or keep away from, if there is something. It is an inclination: you have settled nothing, and others will have their own.
Keep to what you know, and add nothing to your past or to the world. One to three sentences, in your own voice.
</end>"""

    def leaning(self, then=None):
        """What this character is inclined to next, said by the character from what it alone knows, for the
        scene planner as it writes the scene (Context.plan_scene). It is not shown the plan, and what it says
        is kept nowhere: not in its memory, its notes or the record. (A choice used to be made for a
        scene before it was played, and the actor was told it would come to it; the ending was
        kept open meanwhile, and the same question had two answers.)
        then: the hour the scene is played at, when hours pass before it: it is asked as of then."""
        known = [m for m in self.actor_models.known_actors.values() if m.name != 'Viewer']
        prompt = self.LEANING.format(
            name=self.name, who=self.get_character_description(), drives=drives.drive_lines(self), pursuit=self.pursuit_text() or 'Nothing settled yet.',
            feeling=self.emotionalStance.to_string() if getattr(self, 'emotionalStance', None) else 'calm',
            now=record.seen_by(self) + (f"\nThat was then. It is {then:%H:%M} now, {stage.part_of(then)}: the hours between have passed with nothing to tell of them, and you have eaten, drunk and rested." if then is not None else ''),
            lived=self.lived(30) or 'Nothing yet: it is only beginning.', others='\n'.join(f'- {m.name}: {m.relationship or "nothing yet"}' for m in known) or '- nobody')
        for name in (getattr(self, 'unknown_names', None) or ()):   # a name it has not heard is not its to use
            prompt = re.sub(rf'\b{re.escape(name)}\b', 'the stranger', prompt)
        return ' '.join((self.context.llm.ask({}, [UserMessage(content=prompt)], tag='NarrativeCharacter.leaning', temp=0.7, stops=['</end>'], max_tokens=200) or '').split())

    async def negotiate_central_narrative(self, round:int, play_file_content, map_file_content=None):
        """Negotiate the central dramatic question with other characters"""

        mission="""You are {{$name}} engaging in collaborative story development with other characters to establish the central dramatic question that will drive the upcoming improvisational play.
The dramatic question usually revolves around how one or more characters will resolve a conflict, either internal (among conflicting drives or desires) or external (between or among characters).
Rarely, conflict can be achieved through compromise. More often, it must be resolved through making a choice between starkly defined alternatives and living with the resulting gains and losses. """

        suffix = """
# Your Character Profile
{{$character_description}}

## Cast & Setting
**Other Characters:**
{{$other_characters_profiles}}

**Setting & Context:**
{{$setting_background}}

## Negotiation Round {{$round_number}} of 2

**Previous Proposals (if Round 2):**
{{$previous_proposals}}

**Current Proposals on the Table:**
{{$current_proposals}}

** Your Task
Propose or advocate for a central dramatic question that:
1. **Engages your drives** - Creates opportunities/obstacles relevant to your core motivations
2. **Involves other characters** - Requires meaningful interaction with at least 2-3 others present
3. **Fits the setting** - Makes sense given the current context and environment
4. **Creates genuine conflict** - Poses a question where the outcome genuinely matters and isn't predetermined
5. **Has clear stakes** - Everyone understands what's at risk if the question isn't resolved


** Strategic Considerations
- In Round 1: Be bold and advocate for your interests
- In Round 2: Consider compromise positions that serve multiple characters
- Remember: The question you choose will shape the entire narrative arc
- Think about whether you want to be protagonist, antagonist, or catalyst in this conflict

Respond using the following hash-formatted text, where each line consists of a # (hash mark) followed by a tag (text, no spaces), a single space, and the content.
For this request the tags are Question, Why, Reason, Others, Risks.
Close the hash-formatted text with ##  on a separate line, as shown below.
be careful to insert line breaks only where shown, separating a value from the next tag:

#Question central question or conflict terse (6-10 words)
#Why dramatic potential (6-8 words)
#Reason my character's stake in this question or conflict (6-10 words)
#Others roles others play in this central question or conflict (8-12 words)
#Risks weaknesses in this proposal(4-6 words)
##

"""


        response = default_ask(self, view='playwright', prefix=mission, suffix=suffix,
                              addl_bindings={"name": self.name, 
                               "character_description": self.character,
                               "other_characters_profiles": '\n'.join([char.character for char in self.context.actors if char.name != self.name]),
                               "setting_background": self.context.current_state,
                               "previous_proposals": '\n'.join([f'{char.name}: {char.previous_proposal.to_string() if char.previous_proposal else ""}' for char in self.context.actors if char.name != self.name]),
                               "current_proposals": '\n'.join([f'{char.name}: {char.current_proposal.to_string() if char.current_proposal else ""}' for char in self.context.actors if char.name != self.name]),
                               "round_number": round,
                               "play_file_content": play_file_content,
                               "map_file_content": map_file_content if map_file_content else ''},
                              max_tokens=200, tag='NarrativeCharacter.negotiate_central_narrative')
        central_narrative = CentralNarrative.parse_from_hash(response) if response else None
        if central_narrative is None and response:
            # parse_from_hash returns None on a malformed reply; .to_string() below crashed play load
            logger.warning(f'{self.name}: unparseable central narrative proposal in round {round}')
        if central_narrative is not None:
            self.previous_proposal = self.current_proposal
            self.current_proposal = central_narrative
            self.central_narrative = central_narrative.to_string() # store as string, since that is how global central narrative is stored
            #self.context.message_queue.put({'name':self.name, 'text':f'proposes {self.current_proposal.to_string()}\n'})
            await asyncio.sleep(0.4)
        return response
    

        
        
