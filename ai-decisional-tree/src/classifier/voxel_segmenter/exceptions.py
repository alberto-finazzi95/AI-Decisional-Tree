"""
@brief Define errors raised for invalid voxel operations.
"""

import numpy as np


class InvalidVoxelIdBatchError(TypeError):
    """@brief Raised when a voxel batch patient ID is not a string."""

    def __init__(self):
        super().__init__("Voxel batch patient ID must be a string.")


class InvalidVoxelDataBatchError(TypeError):
    """@brief Raised when a voxel batch data is not a pandas DataFrame."""

    def __init__(self):
        super().__init__("Voxel batch data must be a pandas DataFrame.")


class InvalidIteratorFactoryError(TypeError):
    """@brief Raised when the iterator factory is not callable."""

    def __init__(self):
        super().__init__("iterator_factory must be callable.")


class VoxelSegmenterNotFittedError(RuntimeError):
    """@brief Raised when the voxel segmenter is not fitted."""

    def __init__(self):
        super().__init__("VoxelSegmenter is not fitted; call fit() or load a saved model.")


class VoxelBatchMissingColumnsError(ValueError):
    """@brief Raised when a voxel batch is missing required columns."""

    def __init__(self, missing: set[str]):
        super().__init__(f"Voxel batch missing required columns: {sorted(missing)}")


class VoxelBatchNoFeaturesError(ValueError):
    """@brief Raised when a voxel batch contains no image or local-statistic feature columns."""

    def __init__(self):
        super().__init__("Voxel batch contains no image or local-statistic feature columns.")


class VoxelModelInputsError(ValueError):
    """@brief Raised when the voxel model inputs are invalid."""

    def __init__(self):
        super().__init__("Voxel model inputs must be pixel-neighborhood or stat_* feature columns.")


class VoxelFeatureColumnsError(ValueError):
    """@brief Raised when voxel feature columns differ between Parquet batches."""

    def __init__(self):
        super().__init__("Voxel feature columns differ between Parquet batches.")


class VoxelModelFeaturesError(ValueError):
    """@brief Raised when voxel model features contain missing or non-finite values."""

    def __init__(self):
        super().__init__("Voxel model features contain missing or non-finite values.")


class VoxelBatchEmptyError(ValueError):
    """@brief Raised when a voxel batch is empty."""

    def __init__(self):
        super().__init__("Cannot train or evaluate on an empty voxel batch.")


class VoxelLabelsMissingValuesError(ValueError):
    """@brief Raised when voxel labels contain missing values."""

    def __init__(self):
        super().__init__("Voxel labels contain missing values.")


class VoxelCoordinatesMissingValuesError(ValueError):
    """@brief Raised when voxel coordinates contain missing or non-finite values."""

    def __init__(self):
        super().__init__("Voxel coordinates contain missing or non-finite values.")


class InvalidEpochsError(ValueError):
    """@brief Raised when the number of epochs is invalid."""

    def __init__(self, epochs: int):
        super().__init__(f"Epochs must be at least one; got {epochs} epochs.")


class NoTrainingVoxelRowsError(ValueError):
    """@brief Raised when no training voxel rows are provided."""

    def __init__(self):
        super().__init__("No training voxel rows were provided.")


class InvalidTargetClassesError(ValueError):
    """@brief Raised when voxel segmentation has insufficient target classes."""

    def __init__(self, classes: np.ndarray):
        super().__init__(f"Voxel segmentation needs at least two target classes; found {classes.tolist()}")


class VoxelRecordsMissingColumnsError(ValueError):
    """
    @brief Raised when inference records are missing model features or required coordinates.
    """

    def __init__(self, missing_columns: set[str]):
        """
        @brief Create an error listing columns absent from inference records.
        @param missing_columns: Model feature or coordinate columns not found in the records.
        """
        super().__init__(f"Voxel records missing columns: {sorted(missing_columns)}")


class UnseenVoxelTargetClassError(ValueError):
    """
    @brief Raised when validation data contains a target class absent from training.
    """

    def __init__(self, patient_id: str):
        """
        @brief Create an error identifying the validation patient with an unseen class.
        @param patient_id: Patient or study identifier associated with the validation batch.
        """
        super().__init__(f"Validation has an unseen target class ({patient_id}).")


class NoValidationVoxelRowsError(ValueError):
    """
    @brief Raised when validation receives no voxel rows.
    """

    def __init__(self):
        """
        @brief Create an error indicating that no validation rows were evaluated.
        """
        super().__init__("No validation voxel rows were provided.")


class InvalidVoxelSegmenterFileError(TypeError):
    """
    @brief Raised when a saved file does not contain a VoxelSegmenter instance.
    """

    def __init__(self, path: str, expected_type: str):
        """
        @brief Create an error describing the unexpected object loaded from disk.
        @param path: Path of the file that was loaded.
        @param expected_type: Expected class name for the saved object.
        """
        super().__init__(f"Saved object at {path} is not a {expected_type}.")
