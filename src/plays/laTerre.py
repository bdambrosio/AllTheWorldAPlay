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


W = context.Context([J, F],
    """A small 19th century French farming village surrounded by fields ripe with wheat and other crops. 
    It is late afternoon on a hot summer day.""",
    start_time='1860-07-15T17:00:00',
    scenario_module=rural,  # Pass the entire module
    server_name=server_name)
# what kind of play this is, in a sentence. NOT YET READ by any prompt (2026-12-18): the planner and the reader are to be given it
W.kind_of_play = ("A period film drama with a romance inside it: slow, hard, the land counts for more than love. "
                  "It is Jean's and Francoise's, and it may end badly.")
# how this play's pictures are made (sim/stage.py picture and portrait); the default is photographic
W.image_style = 'Watercolor painting in soft pastel tones, loose brushwork, 19th century French countryside'

world.put_at(J, 'MarquartFarm')
# each farm belongs to the father, a supporting actor cast here as its owner
# ... and each father holds the deed to his farm: it passes only when he signs it over, both present
W.cast_part('Marquart', "Marquart, an ageing peasant farmer and a man, Jean's father, owner of MarquartFarm", place='MarquartFarm'
            ).body.inventory.append('MarquartFarm deed')
W.reference_manager.declare_relationship('Marquart', 'father of', 'Jean', 'child_of')
J.look()
world.put_at(F, 'FouanFarm')
W.cast_part('Fouan', "Fouan, an old peasant farmer and a man, Francoise's father, owner of FouanFarm", place='FouanFarm'
            ).body.inventory.append('FouanFarm deed')
W.reference_manager.declare_relationship('Fouan', 'father of', 'Francoise', 'child_of')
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
