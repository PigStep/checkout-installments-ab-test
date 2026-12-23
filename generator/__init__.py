"""Simulation of the checkout installments A/B experiment.

The generator is a black box: the analyst sees only the event log, the users
table, the assignment table and the traffic quality table. Potential outcomes
and the ATE live in ``ground_truth/`` and stay sealed until the analysis is
committed.
"""

from .config import WorldParams
from .design import ExperimentDesign

__all__ = ["WorldParams", "ExperimentDesign"]
