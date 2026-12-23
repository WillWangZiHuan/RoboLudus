"""Shared profile of the egg carton lid and its visible damage mark."""
import numpy as np
import math


def eggs_lid_height(x,y):
    fade=np.clip(min((.0515-abs(x))/.008,(.0325-abs(y))/.008),0,1)
    relief=sum(math.exp(-((x-cx)/.013)**4-((y-cy)/.012)**4) for cx in [-.032,0,.032] for cy in [-.015,.015])
    return .019+.002*relief*fade
