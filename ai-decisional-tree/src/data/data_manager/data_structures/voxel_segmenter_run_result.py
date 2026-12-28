"""Result of training, validating, and saving the voxel segmenter."""

from dataclasses import dataclass

import src.classifier as clf
import src.data.data_manager.data_structures.voxel_segmenter_run_result_key as vdsrk


@dataclass(frozen=True)
class VoxelSegmenterRunResult:
    """
    @brief Group training results, validation metrics, and the saved model location.
    """

    training: clf.VoxelTrainingResult
    validation: clf.VoxelValidationResult
    model_path: str

    def to_dict(self) -> dict[vdsrk.VoxelSegmenterRunResultKey, object]:
        """
        @brief Convert the complete segmenter run result into nested dictionaries.
        @return: Training summary, validation metrics, and model path.
        """
        return {
            vdsrk.VoxelSegmenterRunResultKey.TRAINING: self.training.to_dict(),
            vdsrk.VoxelSegmenterRunResultKey.VALIDATION: self.validation.to_dict(),
            vdsrk.VoxelSegmenterRunResultKey.MODEL_PATH: self.model_path,
        }
