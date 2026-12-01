"""Algorithms that compute an SLM phase pattern for a target amplitude.

Each has the signature method(target_amp (B, C, H, W), cfg: Config) -> phase (B, C, H, W) in radians.
"""

from holo.algorithms.dpac import dpac
from holo.algorithms.gs import gs
from holo.algorithms.sgd import sgd

METHODS = {"gs": gs, "dpac": dpac, "sgd": sgd}
