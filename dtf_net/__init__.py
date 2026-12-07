"""DTF-Net fusion core, partial public release."""
from .model import DTFFusionNet, PriorGuidedGate
from .api import build_fusion_model, fuse_precomputed, load_fusion_checkpoint
__version__ = "0.1.0"
