"""Keys used to serialize voxel validation results."""

from enum import StrEnum


class VoxelValidationResultKey(StrEnum):
    """
    @brief Define dictionary keys for serialized voxel validation results.
    """

    VOXEL_ROWS = "voxel_rows"
    CLASSES = "classes"
    CLASS_COUNTS = "class_counts"
    ACCURACY = "accuracy"
    BALANCED_ACCURACY = "balanced_accuracy"
    RECALL_BY_CLASS = "recall_by_class"
    CONFUSION_MATRIX = "confusion_matrix"
