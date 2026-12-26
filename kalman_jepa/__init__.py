"""
kalman_jepa — Differentiable O(d) Joseph-Form Latent Kalman Filtering for
Uncertainty-Aware Decoder-Free World Models (LeJEPA, DINO-WM, SigLIP).
"""

from .backbones import BACKBONE_SPECS, FrozenBackboneExtractor
from .filter import (
    EMASmoothBaseline,
    GatedHoldBaseline,
    GatedRolloutBaseline,
    KalmanLatentWrapper,
    KalmanNISOnlyView,
    PassthroughBaseline,
)
from .gating import BayesianOutlierGate
from .predictors import SpatialViTPredictor
from .sigreg import SIGRegLoss

__all__ = [
    "BACKBONE_SPECS",
    "FrozenBackboneExtractor",
    "BayesianOutlierGate",
    "SpatialViTPredictor",
    "KalmanLatentWrapper",
    "PassthroughBaseline",
    "EMASmoothBaseline",
    "GatedHoldBaseline",
    "GatedRolloutBaseline",
    "KalmanNISOnlyView",
    "SIGRegLoss",
]
