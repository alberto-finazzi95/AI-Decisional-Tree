"""Validation metrics returned by VoxelSegmenter.evaluate."""

from dataclasses import dataclass

import numpy as np

import src.classifier.voxel_segmenter.data_structures.voxel_result.voxel_result_base as vrb
import src.classifier.voxel_segmenter.data_structures.voxel_result.voxel_validation_result_key as vvrk


@dataclass(frozen=True)
class VoxelValidationResult(vrb.VoxelResultBase):
    """
    @brief Validation input data with internally calculated voxel-level metrics.
    """

    voxel_rows: int
    classes: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]

    @property
    def class_counts(self) -> dict[str, int]:
        """
        @brief Count validation rows for each actual class.
        @return: Mapping from class label to the number of actual rows for that class.
        """
        return {label: sum(self.confusion_matrix[index]) for index, label in enumerate(self.classes)}

    @property
    def recall_by_class(self) -> dict[str, float | None]:
        """
        @brief Calculate recall for each class represented in the model.
        @return: Mapping from class label to recall, or None if validation has no rows for that class.
        """
        recalls: dict[str, float | None] = {}
        class_counts: dict[str, int] = self.class_counts
        for index, label in enumerate(self.classes):
            actual_count: int = class_counts[label]
            recalls[label] = self.confusion_matrix[index][index] / actual_count if actual_count else None
        return recalls

    @property
    def accuracy(self) -> float:
        """
        @brief Calculate the fraction of validation voxels classified correctly.
        @return: Number of correct predictions divided by the number of validation voxels.
        """
        correct: int = sum(self.confusion_matrix[index][index] for index in range(len(self.classes)))
        return correct / self.voxel_rows

    @property
    def balanced_accuracy(self) -> float:
        """
        @brief Calculate the mean recall across classes present in validation data.
        @return: Arithmetic mean of the available per-class recall values.
        """
        present_recalls: list[float] = [recall for recall in self.recall_by_class.values() if recall is not None]
        return float(np.mean(present_recalls))

    def to_dict(self) -> dict[vvrk.VoxelValidationResultKey, object]:
        """
        @brief Serialize the validation inputs and their derived metrics.
        @return: Dictionary keyed by VoxelValidationResultKey, ready for JSON serialization.
        """
        return {
            vvrk.VoxelValidationResultKey.VOXEL_ROWS: self.voxel_rows,
            vvrk.VoxelValidationResultKey.CLASSES: self.classes,
            vvrk.VoxelValidationResultKey.CLASS_COUNTS: self.class_counts,
            vvrk.VoxelValidationResultKey.ACCURACY: self.accuracy,
            vvrk.VoxelValidationResultKey.BALANCED_ACCURACY: self.balanced_accuracy,
            vvrk.VoxelValidationResultKey.RECALL_BY_CLASS: self.recall_by_class,
            vvrk.VoxelValidationResultKey.CONFUSION_MATRIX: self.confusion_matrix,
        }
