"""The engine's own dice: one seed for a performance, written to its trace (run_start), so that the
draws can be made again (ATWAP_SEED=<the seed>). The models are not seeded: the same seed gives the same
town, the same odds and the same turns of luck, never the same words.

Each use draws from a stream of its own, so that one more draw in a talk does not change where the next
danger comes from.
"""
from __future__ import annotations

import os
import random

from utils import choice

_seed, _streams = None, {}


def start(seed=None):
    """A performance begins. seed: to repeat one; else ATWAP_SEED, else a new one. Returns it."""
    global _seed
    _streams.clear()
    _seed = str(seed or os.environ.get('ATWAP_SEED') or random.SystemRandom().randrange(1 << 30))
    choice.rng = rng('choice')
    return _seed


def seed():
    return _seed or start()


def rng(use):
    """The dice for one use, by name ('danger', 'talk')."""
    if use not in _streams:
        _streams[use] = random.Random(f'{seed()}:{use}')
    return _streams[use]
