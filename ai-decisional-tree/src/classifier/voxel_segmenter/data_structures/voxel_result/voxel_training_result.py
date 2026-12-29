"""Training summary returned by VoxelSegmenter.fit."""

from dataclasses import dataclass

import src.classifier.voxel_segmenter.data_structures.voxel_result.voxel_result_base as vrb


@dataclass(frozen=True)
class VoxelTrainingResult(vrb.VoxelResultBase):
    """
    @brief Summary of rows, target distribution, and features used for training.
    """

    rows_seen: int
    class_counts: dict[int, int]
    feature_columns: tuple[str, ...]
