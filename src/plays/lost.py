import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import importlib
import sim.context as context
from sim.narrativeCharacter import NarrativeCharacter
import plays.config as configuration
from sim.cognitive.drives import Drive
importlib.reload(configuration)# force reload in case cached version
server_name = configuration.server_name 
model_name = configuration.model_name
import plays.scenarios.forest as forest

importlib.reload(forest)    
narrative=True

# Character definitions
S = NarrativeCharacter("Samantha", """Samantha, a healthy, dark-haired young woman in grey hiking pants and a blue pendleton shirt. 
You love the outdoors and hiking.
You are intelligent, introspective, philosophical, fearful, and a bit of a romantic. 
You remember your life, though there is a history in it you would rather not talk about. What you cannot remember is how you came to be here: your last day before waking is a blank.
You are informal, chatty and playful when relaxed, but at other times argumentative and defensive.
You are wary of strangers.
You grew up with a stepfather who decided everything, down to what you wore to school, and a mother who let him.
At nineteen you left before breakfast with a rucksack and no note. Your brother Danny was twelve, and you did not wake him to say goodbye.
You send him a postcard from every trailhead and have never put a return address on one.
Since then you leave first: jobs, flats, two men who were kind to you. You call it loving the open road.
You will not be told what to do, even when it is sensible, and you know that about yourself.
What you want, and do not say, is to be somewhere you do not want to leave.
Your name is Samantha.""", 
server_name=server_name)
S.set_drives([
    "find out why you are here, and whether this is a place to get out of or a place to stay",
    "go your own way, into open country and over the next ridge, with nobody deciding for you",
    "belong somewhere, with someone, without wanting to leave; and not fail Danny a second time",
])   # most pressing first; each follows from the backstory above (2026-12-18)

J = NarrativeCharacter("Joe", """Joe, a healthy young man, short beard  and dark hair, in grey chinos and a red t-shirt. 
You are intelligent and self-sufficient, informal and somewhat impulsive. 
You are strong, and think you love the outdoors, but are basically a nerd.
You yearn for something more, but don't know what it is.
You are socially awkward, especially around strangers. 
You speak informally, but occasionally in a 'budding scientist' style.
You remember your life well enough, but not how you came to be here: your last day before waking is a blank.
You had asthma as a boy and spent most of two years indoors, where your mother kept the windows shut and you read field guides in bed.
You can name any tree by its bark and have never spent a night outside.
Your grandfather took you to the creek once, against orders, and showed you how to find north without a compass. It is the best day you remember.
You run tests in a water-quality lab and eat lunch at your bench. The one friend you had moved away two years ago; you meant to call.
You are afraid of being the one who has to be looked after. When you are frightened you explain things.
Nobody has ever needed you for anything, and you would like to find out what that is like.
Your name is Joe.""",
server_name=server_name)
J.set_drives([
    "work out how you came to be here, and find a way out of the forest",
    "keep the two of you safe: know what is around you, and take no risk you have not thought through",
    "be of use to someone, and not be the one who has to be looked after",
])   # most pressing first; each follows from the backstory above (2026-12-18)
#    (a fourth drive, 'immediate physiological needs', doubled what the body already presses on him, and pulled him to chores)
S.add_perceptual_input("You think: This is very, very strange. I'm near panic. Who is this guy? And why can't I remember yesterday?", mode='internal')
J.add_perceptual_input("You think: Ugh. Where am I? How did I get here? Why can't I remember last night? Who is this woman?", mode='internal')
J.add_perceptual_input("You think Whoever she is, she is pretty!", mode='internal')

# Create context with forest scenario
W = context.Context([S, J],
    """A temperate, mixed forest-open landscape with no buildings, no roads, no other signs of humanity. 
    It is early morning on what seems like it will be a warm, sunny day.
    Two people are standing in the middle of the forest, looking around in confusion.""",
    start_time='2024-06-15T07:00:00',
    scenario_module=forest,  # Pass the forest scenario module
    server_name=server_name)
# what kind of play this is, in a sentence: told to the writer of the play book and of each act (sim/book_planner.py kind)
W.kind_of_play = ("A romance with a mystery around it: light, curious, a little eerie. "
                  "What matters is whether these two come to trust each other; the mystery is what tests it.")
W.strangers()   # neither knows the other's name until it is said
# This play has a director (sim/director.py): each performance it writes the question the play
# stands on from this sketch and settles what is so behind it; what these two do about it is theirs.
# how this play's pictures are made (sim/stage.py picture and portrait); the default is photographic
W.image_style = 'Watercolor painting, sunlit, soft pastel tones, loose washes, dappled light, thin mist among the far trees, a quiet air of mystery'

S.look() # get the initial view
J.look()

#narrative='lost.json' # comment this out for normal unscripted play.
