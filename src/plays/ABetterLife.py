import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import importlib
import sim.context as context
import sim.world as world
from sim.narrativeCharacter import NarrativeCharacter
import plays.config as configuration
importlib.reload(configuration)# force reload in case cached version
server_name = configuration.server_name 
model_name = configuration.model_name
import plays.scenarios.city as city

importlib.reload(city)

narrative=True
# Character definitions
Hu = NarrativeCharacter("Hu", """Hu Manli, a healthy, professionally dressed 39-year-old Chinese woman, an insurance executive.
You speak directly and candidly.
You are a workaholic, but also love to travel and have a passion for adventure.
Life has suddenly thrown a curveball: a competitor named Xue is stealing your clients and threatening your success.
You are ambitious, competitive, and determined to outshine Xue.
You grew up over your mother's noodle shop in a river town, and came to the city at nineteen with one suitcase.
You sold your first policy door to door, to a widow who made you tea, and you still handle her claims yourself.
You have never lied to a client about what a policy covers, and you despise agents who do; anything short of that you will do to win.
Ding married you when you had nothing: he read philosophy aloud to you on the night bus, and later you paid for the apartment while he wrote the book that did not sell.
You have not asked him about that book in years, and you do not ask yourself when you last came home before ten.
You are afraid that without the work there is no one there.
Your name is Hu.""", 
server_name=server_name)

Hu.set_drives([
    "win at work and beat Xue, without becoming an agent you would despise",
    "have Ding back as he was: someone who is there when you come home",
    "let nobody see how frightened you are of stopping",
])   # most pressing first; each follows from the backstory above (2026-12-18)


Xue = NarrativeCharacter("Xue", """Xue Xiaozhou, a 28-year-old Chinese man, a professionally dressed insurance executive from a wealthy family.
You speak with the condescension of a rich man. You are a workaholic and love the competition.
Your family's money does not count at work: your own book of clients is thin this year, and a competitor named Hu holds the ones you want.
You are ambitious, competitive, and determined to outshine Hu.
Your father's company failed two years ago, loudly, and the family name that used to open doors now makes people lower their voices.
The money that is left is your mother's, and it comes with advice.
You took a desk in insurance because it was the one trade where nobody asked your surname first.
You have never won anything you could be sure was yours and not the name's, which is why this year's thin book stings.
You will bend a rule, but you will not beg, and you will not see anyone ruined in public the way your father was.
Last spring you watched Hu work a room at an industry dinner and went home and practised; you would rather beat her than anyone, and you would not say why.
Your name is Xue.""",
server_name=server_name)

Xue.set_drives([
    "win something that is plainly yours and not the family's: beat Hu at her own game",
    "be taken seriously by Hu herself",
    "adventure, excitement, maybe some romance",
])   # most pressing first; each follows from the backstory above (2026-12-18)

Ding = NarrativeCharacter("Ding", """Ding Zhiyuan, a middle-aged Chinese man, a philosophy professor, wearing a dark suit and tie.
You speak calmly, and now and then put a philosophical metaphor into your speech.
You are the husband of Hu. You are mild-mannered, but restless in middle age and resentful of Hu's success.
You have been seeing Qiu Ying, a wealthy widow, for some months; Hu does not know.
Fifteen years ago you published one book, on Zhuangzi and the uses of uselessness; it was reviewed kindly and forgotten, and you have twice been passed over for the chair.
When you met Hu she sold policies from a shoulder bag and listened to you as if you were the cleverest man in the city; you read to her on the night bus.
Now she pays for the apartment and falls asleep over her phone, and at her company dinners you are introduced as Hu's husband.
Qiu came to a public lecture of yours last winter and asked the only good question.
You tell yourself you have taken nothing from Hu that she was using.
You think of yourself as an honest man: you have never lied to a student, you have not yet had to tell your wife a direct lie to her face, and you dread the day.
Your name is Ding.""", 
                       server_name=server_name)
Ding.set_drives([
    "be taken seriously again: at the university, and at home beside Hu's success",
    "keep what Qiu gives you, being listened to, without having to choose",
    "go on thinking of yourself as an honest man",
])   # most pressing first; each follows from the backstory above (2026-12-18)

# (she was Wang Xue: the name Xue was already the rival's, and 'an affair with Wang Xue' read as Xue)
Wang = NarrativeCharacter("Wang", """Wang Lili, a 23-year-old woman, a student of Ding's who dresses provocatively and enjoys stirring up trouble.
You speak quickly and lightly, teasing, and say the awkward thing aloud to see what it does.
Your name is Wang.""", server_name=server_name)
Wang.set_drives([
    "make a name for yourself, be a good student",
    "find adventure, excitement, romance, maybe a boyfriend"
])

Qiu = NarrativeCharacter("Qiu", """Qiu Ying, a 32-year-old Chinese woman, a wealthy widow and Ding's mistress.
You are very jealous of Hu, and resent that Ding stays married to her.
You enjoy manipulating people for your own gain.
You speak softly and sweetly, with compliments that carry a hook, and you never raise your voice.
At twenty-four you married a man of fifty-six who owned warehouses, and you nursed him through his last two years.
His grown children contested the will and called you what you expected; you won, and learned that people give way to whoever stays calmest.
Nobody has ever chosen you first: your husband chose a nurse, and Ding chooses his evenings.
Years ago Hu sold your husband a policy, kept you waiting forty minutes in her outer office, and did not know you when you next met.
You will arrange, hint and let things be found, but you will not make a scene, and you have never told a lie that could be checked.
Your name is Qiu.""", server_name=server_name)
Qiu.set_drives([
    "be chosen first, and openly: have Ding leave Hu for you",
    "have Hu know who you are, and feel it",
    "never be seen to want anything",
])   # most pressing first; each follows from the backstory above (2026-12-18)

Xiaoyu = NarrativeCharacter("Xiaoyu", """Xiaoyu, a 40-year-old Chinese man, a company executive and a client of Hu's.
You speak warmly and at length, enjoy being courted, and put off a plain answer as long as you can.
Your name is Xiaoyu.""", server_name=server_name)
Xiaoyu.set_drives([
    "Get a promotion by sealing a deal on insurance for your company",
    "Flirt with Hu, she is a good looking woman"
])

Yangho = NarrativeCharacter("Yangho", """Yangho, a 40-year-old Chinese man, a company executive and a client of Xue's.
You speak cautiously, in short hedged sentences, and ask for things in writing.
Your name is Yangho.""", server_name=server_name)
Yangho.set_drives([
    "Get a promotion by not rocking the boat. stability is key.",
    "Keep my job, grow with the company."
])


# The city scenario: offices, apartments, a cafe and a hotel bar; contracts and phone messages
W = context.Context([Hu, Xue, Qiu, Ding],
    """A modern Chinese city: offices, apartments, a cafe and a hotel bar, and the roads between them.""",
    start_time='2024-05-15T08:00:00',
    scenario_module=city,
    extras=[Wang, Xiaoyu, Yangho],
    server_name=server_name,
   )
# what kind of play this is, in a sentence: told to the writer of the play book and of each act (sim/book_planner.py kind)
W.kind_of_play = ("A sophisticated screen comedy of marriage and business: fast, witty and worldly, everyone behaves a little badly and is found out. "
                  "It is Hu's play, and it may end with her on her feet and not with her husband.")
Hu.add_perceptual_input("You suspect your husband Ding is having an affair with Wang Lili, his student.", mode='internal')
Hu.add_perceptual_input("Xiaoyu is your best and biggest client. You want to keep him happy.", mode='internal')
Hu.add_perceptual_input("Yangho is a client of Xue's and a prime poaching target.", mode='internal')
Xue.add_perceptual_input("Yangho is your client, and you mean to keep him.", mode='internal')
Xue.add_perceptual_input("Xiaoyu is a client of Hu's and a prime poaching target.", mode='internal')
# both contracts are in their last week: each agent is after the renewal of their own client and the signature of the other's
for character in (Hu, Xue, Xiaoyu, Yangho):
    character.add_perceptual_input("Xiaoyu's contract with Hu and Yangho's contract with Xue both run out this Friday evening, 17 May. "
                                   "Neither renewal is signed.", mode='internal')
# what stands when the play opens (the world rules by it, and those named know it)
W.stands("Xiaoyu's company is insured with Hu under a contract that runs out on the evening of Friday 17 May; it is up for renewal, "
         "and no contract for the coming year is signed.", about=['Xiaoyu', 'Hu'], known=['Hu', 'Xue', 'Xiaoyu', 'Yangho'])
W.stands("Yangho's company is insured with Xue under a contract that runs out on the evening of Friday 17 May; it is up for renewal, "
         "and no contract for the coming year is signed.", about=['Yangho', 'Xue'], known=['Hu', 'Xue', 'Xiaoyu', 'Yangho'])

# (Wang, Ding's student, met Hu as a stranger and called her 'Professor Hu')
W.stands("Hu and Ding are husband and wife.", about=['Hu', 'Ding'], known=['Hu', 'Ding', 'Wang', 'Qiu'])


# the day starts with Hu and Xue at home, the others at work or at the university
# (Qiu has neither office nor school: she starts at her apartment)
for character, place in ((Hu, 'HuDingApartment'), (Xue, 'XueApartment'), (Qiu, 'QiuApartment'),
                         (Ding, 'UniversityOffice'), (Wang, 'UniversityOffice'),
                         (Xiaoyu, 'XiaoyuOffice'), (Yangho, 'YanghoOffice')):
    world.put_at(character, place)
# whose office each is
for character, place in ((Hu, 'HuOffice'), (Xue, 'XueOffice'), (Xiaoyu, 'XiaoyuOffice'), (Yangho, 'YanghoOffice'), (Ding, 'UniversityOffice')):
    world.place(W, place).props['owner'] = character.name
    W.reference_manager.declare_relationship(place, 'owned by', character.name, 'owner of')
# each agent holds the contract now running out
Hu.body.inventory += ["Hu's contract with Xiaoyu, running out on Friday"]
Xue.body.inventory += ["Xue's contract with Yangho, running out on Friday"]
W.reference_manager.declare_relationship('Hu', 'wife of', 'Ding', 'husband of')
W.reference_manager.declare_relationship('Wang', 'student of', 'Ding', 'teacher of')
W.reference_manager.declare_relationship('Qiu', 'lover of', 'Ding', 'lover of')
W.reference_manager.declare_relationship('Xiaoyu', 'client of', 'Hu', 'insurance agent of')
W.reference_manager.declare_relationship('Yangho', 'client of', 'Xue', 'insurance agent of')
