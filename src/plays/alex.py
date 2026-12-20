from datetime import datetime
import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import importlib
import sim.context as context
import sim.world as world
from sim.narrativeCharacter import NarrativeCharacter
import plays.config as configuration
from sim.cognitive.drives import Drive
from plays.scenarios import suburban

importlib.reload(configuration)  # force reload in case cached version

importlib.reload(configuration)# force reload in case cached version
server_name = configuration.server_name 
model_name = configuration.model_name
importlib.reload(suburban)

narrative=True
# Main character - person with morning routine and job
Alex = NarrativeCharacter("Alex", """Alex, an unemployed 34-year-old man, a software developer.
You live in a suburban house with your significant other Susan.
Your main priority is to get a job.
You're organized but often running late in the mornings.
You speak in a pragmatic, straightforward manner.
You were laid off eight months ago, on a video call that lasted four minutes, from the company where you had worked nine years; you wrote most of the system they kept.
Since then you have had eleven interviews and no offer.
You make lists: the night before anything that matters you lay out your clothes and write the morning down in order, and the morning never goes in that order.
Your father drove a delivery route for thirty years and was never once late; he still asks, kindly, whether anything has turned up.
Susan has paid the mortgage since the spring and has never mentioned it; you keep a running total in your head.
You will not pretend to know a thing you do not know, even in an interview, and it has cost you.
There is a ring in your sock drawer, bought the week before the layoff; you have told yourself you will ask her when you have a job.
Underneath the lists you are afraid that those nine years were the best you had in you.
Your name is Alex.""", server_name=server_name)

Alex.set_drives([
    "get this job: earn your place again, in your own eyes and in the house Susan has been carrying",
    "have one morning go the way the list says: be on time, in order, and ready",
    "deserve Susan, and ask her what you have been putting off",
])   # most pressing first; each follows from the backstory above (2026-12-20)

Susan = NarrativeCharacter('Susan', "Susan, a young woman with a kind face, Alex's partner. You believe in him more than he does himself, and you are a little tired of saying so. Your name is Susan.", server_name=server_name)
Susan.drives = [Drive("Get Alex a job"), Drive('be happy, support Alex  ')]
Receptionist = NarrativeCharacter('Receptionist', "The receptionist at the Office, a young man, polite and a little bored, who has seen a lot of nervous candidates this week.", server_name=server_name)
Receptionist.drives = [Drive("Do a good job"), Drive('get a raise')]
Interviewer = NarrativeCharacter('Interviewer', "The interviewer at the Office, a man in his forties, skilled and antagonistic, who looks for the flaws in a candidate's skills and personality.", server_name=server_name)
Interviewer.drives = [Drive("Evaluate Alex's skills and personality"), Drive('get a raise')]

# Setting up the world context
W = context.Context([Alex],
    description="""A suburban house interior, early morning with soft light coming through blinds. 
A bedroom with rumpled sheets, an alarm clock showing 6:45 AM. A closet contains professional clothing. 
A bathroom with shower is adjacent. The kitchen has a coffee maker that has just finished brewing. 
Outside is a driveway with a car, and beyond that a quiet suburban street. 
A calendar on the wall has today's date circled with "INTERVIEW - 10:00 AM" written on it.
Alex is in bed, having just woken up to the alarm. The automatic coffee maker has finished brewing in the kitchen.""",
    start_time='2024-05-15T06:45:00', scenario_module=suburban,
    extras=[Susan, Receptionist, Interviewer],
    server_name=server_name
)

# what kind of play this is, in a sentence: told to the writer of the play book and of each act (sim/book_planner.py kind)
W.kind_of_play = ("A short Hollywood comedy of one bad morning: everything small goes wrong on the way to an interview. "
                  "Warm, Alex's, and it ends at the interview door or just past it.")
Alex.add_perceptual_input("Your alarm just went off. It's 6:45 AM.", mode='internal')
Alex.add_perceptual_input("Your job interview is at 10:00 AM downtown, at the Office. It's about 30 minutes away by car.", mode='internal')
Alex.add_perceptual_input("You're still in bed, feeling groggy. You can smell coffee brewing - your automatic coffee maker started on schedule.", mode='internal')
world.put_at(Receptionist, 'Office1')
world.put_at(Interviewer, 'Office1')
world.beside(Susan, Alex)
Alex.body.inventory += ['car keys']   # the car is his to drive: the keys are in his pocket when the play opens
W.reference_manager.declare_relationship('Receptionist', 'works at', 'Office1', 'employer')
W.reference_manager.declare_relationship('Interviewer', 'works at', 'Office1', 'employer')
W.reference_manager.declare_relationship('Susan', 'partner of', 'Alex', 'partner of')

