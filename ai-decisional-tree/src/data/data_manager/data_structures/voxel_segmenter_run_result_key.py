"""Keys used to serialize voxel segmenter run results."""

from enum import StrEnum


class VoxelSegmenterRunResultKey(StrEnum):
    """
    @brief Define dictionary keys for serialized voxel segmenter run results.
    """

    TRAINING = "training"
    VALIDATION = "validation"
    MODEL_PATH = "model_path"
