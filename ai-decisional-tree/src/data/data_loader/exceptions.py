"""
@brief Define errors raised during dataset download and validation.
"""

import src.data.common as dcm


class DatasetLoadError(RuntimeError):
    """
    @brief Raised when dataset download attempts are exhausted.
    """

    def __init__(self, dataset_name: str, tentatives: int):
        """
        @brief Create an error identifying a dataset download that exhausted its attempts.
        @param dataset_name: Dataset identifier to download.
        @param tentatives: Number of attempted downloads.
        """
        super().__init__(f"Failed to download dataset {dataset_name} after {tentatives} attempts.")


class MissingFilesError(FileNotFoundError):
    """
    @brief Raised when expected dataset files are missing.
    """

    def __init__(self, dataset_type: dcm.DatasetType, missing_files: list):
        """
        @brief Create an error listing files missing from a dataset split.
        @param dataset_type: Dataset split to process or retrieve.
        @param missing_files: Paths that were not found.
        """
        super().__init__(f"Missing files for {dataset_type.value} dataset: {missing_files}")


class StudyCatalogNotFound(KeyError):
    """
    @brief Raised when a study catalog for a split is unavailable.
    """

    def __init__(self, dataset_type: dcm.DatasetType):
        """
        @brief Create an error identifying the split without a study catalog.
        @param dataset_type: Dataset split to process or retrieve.
        """
        super().__init__(f"Study catalog not found for dataset type: {dataset_type.value}")


class InvalidVoxelBatchSizeError(ValueError):
    """
    @brief Raised when a voxel batch size is not positive.
    """

    def __init__(self, batch_size: int):
        """
        @brief Create an error identifying an invalid voxel batch size.
        @param batch_size: Requested maximum number of voxel rows per batch.
        """
        super().__init__(f"batch_size must be greater than zero; got {batch_size}.")


class DatasetSummaryNotLoadedError(ValueError):
    """
    @brief Raised when voxel batches are requested for a split without a loaded summary.
    """

    def __init__(self, dataset_type: dcm.DatasetType):
        """
        @brief Create an error identifying the split whose summary is unavailable.
        @param dataset_type: Dataset split requested for voxel batch iteration.
        """
        super().__init__(f"Dataset split has not been loaded: {dataset_type}")


class MissingVoxelParquetError(FileNotFoundError):
    """
    @brief Raised when a patient voxel Parquet file is missing.
    """

    def __init__(self, patient_id: str, path: str):
        """
        @brief Create an error identifying the missing patient Parquet file.
        @param patient_id: Patient or study identifier associated with the file.
        @param path: Expected path of the voxel Parquet file.
        """
        super().__init__(f"Missing voxel Parquet for patient {patient_id}: {path}")


class VoxelParquetReadError(RuntimeError):
    """
    @brief Raised when a patient voxel Parquet file cannot be opened or read.
    """

    def __init__(self, patient_id: str, path: str, operation: str):
        """
        @brief Create an error describing a failed Parquet operation.
        @param patient_id: Patient or study identifier associated with the file.
        @param path: Path of the voxel Parquet file.
        @param operation: Description of the failed operation.
        """
        super().__init__(f"{operation} for patient {patient_id}: {path}")


class VoxelParquetMissingColumnsError(ValueError):
    """
    @brief Raised when a patient voxel Parquet schema lacks required columns.
    """

    def __init__(self, patient_id: str, missing_columns: set[str]):
        """
        @brief Create an error listing required columns absent from a Parquet file.
        @param patient_id: Patient or study identifier associated with the file.
        @param missing_columns: Required column names not present in the schema.
        """
        super().__init__(
            f"Parquet for patient {patient_id} is missing columns {sorted(missing_columns)}; "
            "regenerate volume exports with voxel coordinates."
        )


class VoxelParquetSchemaMismatchError(ValueError):
    """
    @brief Raised when patient voxel Parquet files have inconsistent schemas.
    """

    def __init__(self, patient_id: str, path: str):
        """
        @brief Create an error identifying a Parquet schema inconsistent with prior files.
        @param patient_id: Patient or study identifier associated with the file.
        @param path: Path of the Parquet file with the inconsistent schema.
        """
        super().__init__(f"Voxel Parquet schema differs for patient {patient_id}: {path}")


class VoxelParquetNullValuesError(ValueError):
    """
    @brief Raised when voxel coordinates or target labels contain null values.
    """

    def __init__(self, path: str):
        """
        @brief Create an error identifying a Parquet file with null coordinates or labels.
        @param path: Path of the Parquet file containing null values.
        """
        super().__init__(f"Null coordinates or labels in voxel Parquet: {path}")
