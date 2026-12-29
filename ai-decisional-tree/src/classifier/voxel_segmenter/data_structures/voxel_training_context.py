from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

import src.classifier.voxel_segmenter.data_structures.voxel_batch_factory as vbf


@dataclass(frozen=True)
class VoxelTrainingContext:
    """
    @brief Immutable configuration and fitted preprocessing state for one training run.
    """

    batches: vbf.VoxelBatchFactory
    epochs: int
    scaler: StandardScaler
    feature_columns: list[str]
    classes: np.ndarray
    class_weights: dict[int, float]
