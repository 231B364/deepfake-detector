"""Deepfake & AI-generated image detector.

Core package: data loading, models, training, evaluation, inference and Grad-CAM.
"""

__version__ = "1.0.0"

# Label convention used everywhere in this project:
#   0 -> real (camera / human-made)
#   1 -> fake (AI-generated or manipulated)
CLASS_NAMES = ["real", "fake"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

DEFAULT_CHECKPOINT = "models/deepfake_detector.pt"
