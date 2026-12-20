import sys, os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import importlib
import sim.context as context
import sim.world as world
from sim.narrativeCharacter import NarrativeCharacter
import plays.config as configuration
from sim.cognitive.drives import Drive
from plays.scenarios import rural

importlib.reload(configuration)# force reload in case cached version
server_name = configuration.server_name 
model_name = configuration.model_name
importlib.reload(rural)

narrative=True
J = NarrativeCharacter("Jean", """Jean Marquart, a hardworking young unmarried peasant farmer working his father's farm. 
You left military service to return to the family farm.
You are strong, honest and committed to working the land, but have a quick temper.
You hope to inherit a share of the family farm and make a living as a farmer.
You speak plainly and directly, in English with a French peasant's turns of phrase, as a volatile 19th-century peasant speaks to an acquaintance.
You were drawn for the army at twenty and served seven years; you were at Solferino, and you do not talk about what a field looks like afterwards.
Your mother died while you were away, and you learned of it by letter two months late.
You came home last autumn expecting your place and found your father grown used to deciding alone; he calls you 'the soldier' in front of the hired men.
In the regiment you beat a corporal who was cheating a recruit and spent a month in the cells for it; you are not sorry, and you are afraid of what your hands did.
You will not take what is not yours, and you will not stand by while anyone is cheated of what is.
At Easter you carried Francoise's baskets from market as far as the cross; neither of you has spoken of it.
Your name is Jean.""", server_name=server_name)
J.set_drives([
    "a place that is yours by right: your share of the land you work, and your father's acknowledgement",
    "Francoise as a wife, honestly won",
    "keep your temper in hand: never again do what your hands did",
])   # most pressing first; each follows from the backstory above (2026-12-18)

F = NarrativeCharacter("Francoise", """Francoise Fouan, an attractive unmarried young woman from a neighboring peasant family in the same village as Jean.
You are hardworking and stoic, accustomed to the unending labor required on a farm.
You conceal your feelings and speak carefully, knowing every word will be gossiped about in the village.
You dream of marrying and having a farm of your own to manage one day.
You speak carefully, in English with a French peasant's turns of phrase, as a 19th-century young woman speaks to an acquaintance.
Your mother died when you were twelve, and you have kept your father's house since.
Your elder sister married into the next village with a dowry that took the best meadow, and has not asked after you since the wedding.
Two years ago a miller's son courted you and withdrew when he learned how little land would come with you; the village knew before you did.
You have watched old neighbours sign their land over to their children and end begging soup at their own table, and you have told your father you will never ask him to sign.
What is yours is yours, and what is not you will not touch; you would go without sooner than be given a thing out of pity.
At Easter Jean Marquart carried your baskets from market as far as the cross; you let him, and you have thought about why.
Your name is Francoise.""", server_name=server_name)
F.set_drives([
    "a farm and household of your own, come by fairly: nothing taken, nothing given in pity",
    "never again be the one the village talks about",
    "Jean's regard, without having to ask for it",
    "keep your father's house running",
])   # most pressing first; each follows from the backstory above (2026-12-18)


# Buteau and what the two fathers want are filled in from Zola's La Terre (2026-12-19, a private test of the act-level
# changes; laTerre.py is as it was). In the novel Buteau is Fouan's son and Lise's husband; here, where Fouan is
# Francoise's father, he is the husband of her elder sister.
B = NarrativeCharacter("Buteau", """Buteau, a thick-set peasant farmer of thirty and a man, husband of Lise, who is Fouan's elder daughter and Francoise's sister.
You farm a small holding in the next village that came to you with Lise, and it is not enough; land is the only thing you have ever wanted.
You are loud, jovial and hard, quick to laugh and quicker to bully, and you take a refusal as an insult.
You speak coarsely and heartily, in English with a French peasant's turns of phrase, as a 19th-century peasant who means to get his way speaks to family.
Your own father divided his land between his children while he lived; you thought your lot the worst of the draw and sulked two years before you would take it.
You married Lise only after her child was born and her dowry meadow was sure.
You have come over to old Fouan's for the harvest, to lend your arms, as you say; Lise has stayed at home with the child.
You reckon the old man is failing, and that the farm and its strips ought to come whole to Lise, and so to you, before some husband of Francoise's has a claim on half.
You have always liked the look of Francoise, and you do not see why a girl living on family land should be anybody's but the family's.
You do not call any of this wrong: land that is divided is land that is lost.
Your name is Buteau.""", server_name=server_name)
B.set_drives([
    "the Fouan land, whole and in your hands: the deeds signed over to Lise and you before the old man dies",
    "Francoise kept unmarried and on the farm, where you can get at her",
    "never be made a fool of or bested in front of the village",
])   # most pressing first

W = context.Context([J, F, B],
    """A small 19th century French farming village surrounded by fields ripe with wheat and other crops. 
    It is late afternoon on a hot summer day.""",
    start_time='1860-07-15T17:00:00',
    scenario_module=rural,  # Pass the entire module
    server_name=server_name)
# what kind of play this is, in a sentence: told to the writer of the play book and of each act (sim/book_planner.py kind)
W.kind_of_play = ("A period film drama with a romance inside it: slow, hard, the land counts for more than love. "
                  "It is Jean's and Francoise's, and it may end badly.")
# how this play's pictures are made (sim/stage.py picture and portrait); the default is photographic
W.image_style = 'Watercolor painting in soft pastel tones, loose brushwork, 19th century French countryside'

world.put_at(J, 'MarquartFarm')
# each farm belongs to the father, a supporting actor cast here as its owner
# ... and each father holds the deed to his farm: it passes only when he signs it over, both present
W.cast_part('Marquart', "Marquart, an ageing peasant farmer and a man, Jean's father, owner of MarquartFarm. A widower who has run the farm alone "
            "for seven years and grown used to it. He speaks little and drily, gives orders as remarks, and answers a question with another.",
            place='MarquartFarm', wants=("go on deciding everything on your own land for as long as you can stand",
                                         "see Jean married to a girl who brings land with her, not one who takes it")
            ).body.inventory.append('MarquartFarm deed')
W.reference_manager.declare_relationship('Marquart', 'father of', 'Jean', 'child_of')
J.look()
world.put_at(F, 'FouanFarm')
W.cast_part('Fouan', "Fouan, an old peasant farmer and a man, Francoise's father, owner of FouanFarm. Past seventy, bent, his arms no longer "
            "good for a day's reaping. He speaks slowly, in proverbs and complaints, and goes deaf when he is pressed.",
            place='FouanFarm', wants=("keep your deeds in your own hands until you die: a man who has given is a man who begs",
                                      "have the wheat brought in and peace at your table")
            ).body.inventory.append('FouanFarm deed')
W.reference_manager.declare_relationship('Fouan', 'father of', 'Francoise', 'child_of')
world.put_at(B, 'FouanFarm')
W.reference_manager.declare_relationship('Buteau', 'brother-in-law of', 'Francoise', 'sister-in-law of')
W.reference_manager.declare_relationship('Buteau', 'son-in-law of', 'Fouan', 'father-in-law of')
W.stands("Buteau is the husband of Lise, Fouan's elder daughter and Francoise's sister; they farm in the next village, and he has come "
         "to Fouan's farm for the harvest.", about=['Buteau', 'Fouan', 'Francoise'], known=['Jean', 'Francoise', 'Buteau', 'Marquart', 'Fouan'])
W.stands("The wheat on both families' land stands ripe and uncut.", about=['Marquart', 'Fouan'], known=['Jean', 'Francoise', 'Buteau', 'Marquart', 'Fouan'])
# each family also holds two strips of wheat land beside its farm (rural.py Strip), each with a deed of
# its own in the father's hands: land that can be divided, where a farm passes whole
import sim.survival as survival
for farm, father in (('MarquartFarm', 'Marquart'), ('FouanFarm', 'Fouan')):
    fx, fy = world.place(W, farm).xy
    for dx in (200, -200):      # metres east and west of the farmhouse
        xy = (fx + dx, fy)
        strip, _ = survival.add_place(W, 'Strip', f'a strip of wheat land beside {farm}', xy)
        W.cast_part(father, place=strip).body.inventory.append(f'{strip} deed')
J.add_perceptual_input("You think – Another long day of toil in the fields. When will I get my fair share of this land that I pour my sweat into? I returned from the army to be a farmer, not a lackey for my family.", mode='internal')
J.add_perceptual_input("You think - That Francoise is a hard worker, and pretty too. If I ever had my own farm she would be a good partner.", mode='internal')
F.add_perceptual_input("You think – I saw that Jean Marquart again in the field. He works so hard for his family. Seems to have a chip on his shoulder though. Best not to stare and set the gossips' tongues wagging.", mode='internal')
B.add_perceptual_input("You think - The old man can hardly lift a sickle. Another year of this and some stranger marries the girl and walks off with half of it.", mode='internal')
