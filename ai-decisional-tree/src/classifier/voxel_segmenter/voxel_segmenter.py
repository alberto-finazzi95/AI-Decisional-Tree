"""
@brief Train and apply an incremental classifier to voxel-level Parquet records.
"""

from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
import pandas as pd
from numpy import ndarray
from pandas import DataFrame
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

import src.classifier.voxel_segmenter.data_structures as vds
import src.classifier.voxel_segmenter.exceptions as ex
import src.common.data_structures as ds
from src.common.data_structures import ParamName


class VoxelSegmenter:
    """
    @brief Incremental voxel classifier trained from patient Parquet batches.

    The model uses image-neighborhood and local-statistic columns. Voxel
    coordinates and normalized slice position are retained for mapping
    predictions back to exported voxels, but are not model inputs.
    """

    RANDOM_STATE: int = 42
    TEN_MILLION: int = 10_000_000
    REQUIRED_COORDINATE_COLUMNS: list[str] = list(ds.REQUIRED_COORDINATE_COLUMNS)

    def __init__(self, random_state: int = -1):
        self._random_state: int = random_state if random_state >= 0 else self.RANDOM_STATE
        self._scaler: StandardScaler | None = None
        self._classifier: SGDClassifier | None = None
        self._feature_columns: list[str] = []
        self._classes: np.ndarray = np.ndarray([])
        self._class_counts: dict[int, int] = {}

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """
        @brief Return the fitted voxel model input columns.
        """
        self._require_fitted()
        return tuple(self._feature_columns)

    @property
    def classes(self) -> set[object]:
        """
        @brief Return mask classes learned during training.
        """
        self._require_fitted()
        return set(self._classes.tolist())

    def _require_fitted(self) -> None:
        """
        @brief Raise an exception if the model is not fitted.
        @throws RuntimeError: When the model is not fitted.
        """
        if all(
            (
                self._is_scaler_defined(),
                self._is_classifier_defined(),
                self._is_classes_defined(),
                self._is_feature_columns_defined(),
            )
        ):
            return
        raise ex.VoxelSegmenterNotFittedError()

    def _is_scaler_defined(self) -> bool:
        """
        @brief Return True if the scaler is defined, False otherwise.
        """
        return self._scaler is not None

    def _is_classifier_defined(self) -> bool:
        """
        @brief Return True if the classifier is defined, False otherwise.
        """
        return self._classifier is not None

    def _is_classes_defined(self) -> bool:
        """
        @brief Return True if the classes are defined, False otherwise.
        """
        return self._classes.size > 0

    def _is_feature_columns_defined(self) -> bool:
        """
        @brief Return True if the feature columns are defined, False otherwise.
        """
        return bool(self._feature_columns)

    @classmethod
    def _get_feature_columns(cls, frame: pd.DataFrame, expected_features: list[str]) -> list[str]:
        """
        @brief Return the feature columns from a voxel DataFrame.
        @param frame: Voxel DataFrame produced by VolumeManager or DataLoader.
        @param expected_features: List of expected feature column names.
        @return: List of feature column names, excluding coordinates and target.
        @throws VoxelBatchMissingColumnsError: When required coordinate or target columns are missing.
        @throws VoxelBatchNoFeaturesError: When no feature columns are present.
        @throws VoxelModelInputsError: When feature columns do not start with "pixel_" or "stat_"."
        """
        # Check for required coordinate and target columns.
        missing: set[str] = ds.REQUIRED_COORDINATE_WITH_TARGET_COLUMNS.difference(frame.columns)
        if missing:
            raise ex.VoxelBatchMissingColumnsError(missing)
        # Extract feature columns
        features: list[str] = VoxelSegmenter.get_model_feature_columns(frame)
        # Validate that feature columns are present and have the expected prefixes
        if not features:
            raise ex.VoxelBatchNoFeaturesError()
        if not all(ds.is_feature_column(column) for column in features):
            raise ex.VoxelModelInputsError()
        # Validate that the feature columns match the expected features
        if expected_features and features != expected_features:
            raise ex.VoxelFeatureColumnsError()
        return features

    @classmethod
    def get_model_feature_columns(cls, frame: DataFrame) -> list[ParamName | Any]:
        """
        @brief Return the feature columns from voxel DataFrame.
        @param frame: Voxel DataFrame produced by VolumeManager or DataLoader.
        @return: List of feature column names, excluding coordinates and target."""
        return [column for column in frame.columns if column not in ds.COORDINATE_WITH_TARGET_COLUMNS]

    def _validated_arrays(
        self,
        frame: pd.DataFrame,
        expected_features: list[str],
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        @brief Validate the voxel batch and return the feature arrays.
        @param frame: Voxel DataFrame produced by VolumeManager or DataLoader.
        @param expected_features: List of expected feature column names.
        @return: Tuple of feature values, labels, and feature column names.
        """
        # Validate the voxel batch and return the feature arrays
        features: list[str] = self._get_feature_columns(frame, expected_features)
        # Extract feature values, labels, and  check coordinates
        values: np.ndarray = self._get_values(frame, features)
        labels: np.ndarray = self._get_labels(frame)
        self._get_coordinates(frame)
        return values, labels, features

    @staticmethod
    def _get_values(frame: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
        """
        @brief Extract feature values from a voxel DataFrame.
        @param frame: Voxel DataFrame produced by VolumeManager or DataLoader.
        @param feature_columns: List of feature column names to extract.
        @throws VoxelModelFeaturesError When feature values contain missing or non-finite values.
        @return: Numpy array of feature values.
        """
        values: np.ndarray = frame[feature_columns].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(values).all():
            raise ex.VoxelModelFeaturesError()
        return values

    @staticmethod
    def _get_labels(frame: pd.DataFrame) -> np.ndarray:
        """
        @brief Extract labels from a voxel DataFrame.
        @param frame: Voxel DataFrame produced by VolumeManager or DataLoader.
        @throws VoxelLabelsMissingValuesError: When labels contain missing values.
        @throws VoxelBatchEmptyError: When the voxel batch is empty.
        @return: Numpy array of labels.
        """
        labels: np.ndarray = frame[ds.ParamName.TARGET].to_numpy()
        if 0 == len(labels):
            raise ex.VoxelBatchEmptyError()
        if pd.isna(labels).any():
            raise ex.VoxelLabelsMissingValuesError()
        return labels

    @staticmethod
    def _get_coordinates(frame: pd.DataFrame) -> np.ndarray:
        """
        @brief Extract coordinates from a voxel DataFrame.
        @param frame: Voxel DataFrame produced by VolumeManager or DataLoader.
        @throws VoxelCoordinatesMissingValuesError: When coordinates contain missing or non-finite values.
        @return: Numpy array of coordinates.
        """
        coordinates: np.ndarray = frame[VoxelSegmenter.REQUIRED_COORDINATE_COLUMNS].to_numpy()
        if not np.isfinite(coordinates).all():
            raise ex.VoxelCoordinatesMissingValuesError()
        return coordinates

    @staticmethod
    def _get_label_item(label: Any) -> int:
        """
        @brief Return a class label as a Python integer.
        @param label: A label which may be a numpy scalar or a regular object.
        @return: The integer label value.
        """
        return int(label)

    @staticmethod
    def _get_class_counts(class_counts: dict[int, int], key: int, count: int) -> int:
        """
        @brief Get the updated class count for a given label.
        @param class_counts: Dictionary mapping class labels to their frequencies.
        @param key: The label for which to get the count.
        @param count: The count to add for the given label.
        @return: The updated count for the given label.
        """
        return class_counts.get(key, 0) + int(count)

    def _accumulate_class_counts(self, class_counts: dict[int, int], labels: np.ndarray) -> None:
        """
        @brief Add the label frequencies from one batch to the overall class counts.
        @param class_counts: Dictionary mapping class labels to their frequencies.
        @param labels: Numpy array of labels.
        """
        # Count the occurrences of each unique label in the current batch and update the overall class counts
        classes, counts = np.unique(labels, return_counts=True)
        # Update the overall class counts with the counts from the current batch
        for label, count in zip(classes, counts, strict=True):
            key = self._get_label_item(label)
            class_counts[key] = self._get_class_counts(class_counts, key, count)

    def _fit_scaler(
        self,
        batches: vds.VoxelBatchFactory,
    ) -> tuple[StandardScaler, dict[int, int], list[str], int]:
        """
        @brief Fit feature scaling and count target classes in a first batch pass.
        @param batches: Factory returning a fresh iterator over training Parquet batches.
        @return: Tuple of fitted scaler, class counts, feature columns, and total rows seen
        """
        # Standardize each feature column independently by subtracting its learned mean
        # and dividing by its learned standard deviation, so differently scaled inputs
        # contribute on comparable ranges during SGD optimization. partial_fit updates
        # these statistics batch by batch, avoiding the need to hold all voxel rows in
        # memory; the fitted scaler is later reused to transform training and prediction
        # batches consistently. Constant-valued features are handled by StandardScaler.
        scaler: StandardScaler = StandardScaler()
        # Initialize class counts, feature columns, and total rows seen
        class_counts: dict[int, int] = {}
        feature_columns: list[str] = []
        rows_seen: int = 0
        # Iterate over batches to fit the scaler and count classes
        for patient_id, frame in batches():
            # Validate the voxel batch and extract feature arrays
            values, labels, current_features = self._validated_arrays(frame, feature_columns)
            num_labels: int = len(labels)
            # If feature_columns is empty, set it to the current features
            if not feature_columns:
                feature_columns = current_features
            # Fit the scaler incrementally and count class occurrences
            scaler.partial_fit(values)
            # Accumulate class counts for the current batch
            self._accumulate_class_counts(class_counts, labels)
            # Update the total number of rows seen
            rows_seen += num_labels
            # Print progress every 10 million rows
            if rows_seen and rows_seen % self.TEN_MILLION < num_labels:
                print(f"[Segmenter] scaling/counting: {rows_seen:,} voxel rows ({patient_id})")
        # Validate that at least one row and feature column were seen
        if not rows_seen or not feature_columns:
            raise ex.NoTrainingVoxelRowsError()
        return scaler, class_counts, feature_columns, rows_seen

    @staticmethod
    def _get_classes_and_weights(class_counts: dict[int, int]) -> tuple[np.ndarray, dict[int, float]]:
        """
        @brief Validate class counts and calculate balanced weights for each class.
        @param class_counts: Dictionary mapping class labels to their occurrence counts.
        @return: Tuple of class labels and their corresponding balanced weights.
        """
        # Validate that there are at least two classes for training
        classes: np.ndarray = np.asarray(sorted(class_counts))
        num_classes: int = len(classes)
        # If there are fewer than two classes, raise an error indicating insufficient target classes
        if num_classes < 2:
            raise ex.InvalidTargetClassesError(classes)
        total_rows: int = sum(class_counts.values())
        # Calculate balanced weights for each class based on their occurrence counts
        class_weights: dict[int, float] = {
            label: total_rows / (num_classes * count) for label, count in class_counts.items()
        }
        return classes, class_weights

    def _train_classifier_batch(
        self,
        classifier: SGDClassifier,
        frame: pd.DataFrame,
        context: vds.VoxelTrainingContext,
        rng: np.random.Generator,
        first_batch: bool,
    ) -> int:
        """
        @brief Train the classifier on a single voxel batch.
        @param classifier: The incremental classifier to train.
        @param frame: The DataFrame containing the voxel data for the current batch.
        @param context: The training context with preprocessing state and class metadata.
        @param rng: A random number generator for reproducible shuffling.
        @param first_batch: A flag indicating if this is the first batch being trained.
        @return: The number of rows in the current batch.
        """
        # Validate the voxel batch and extract feature arrays
        values, labels, _ = self._validated_arrays(frame, context.feature_columns)
        num_labels: int = len(labels)
        # Shuffle the batch to avoid bias in incremental training and apply scaling and class weights
        order: np.ndarray = rng.permutation(num_labels)
        # Apply the fitted scaler to the feature values and reorder labels and sample weights accordingly
        values = context.scaler.transform(values[order])
        # Compute sample weights based on class weights for the shuffled labels
        labels = labels[order]
        # Compute sample weights for the current batch based on class weights
        sample_weights: np.ndarray = self._get_sample_weights(labels, context.class_weights)
        # Perform a partial fit on the classifier with the current batch data
        self._partial_fit(classifier, values, labels, context.classes, sample_weights, first_batch)
        return num_labels

    @classmethod
    def _get_sample_weights(cls, labels: np.ndarray, class_weights: dict[int, float]) -> np.ndarray:
        """
        @brief Compute sample weights for a batch based on class weights.
        @param labels: Numpy array of labels for the current batch.
        @param class_weights: Dictionary mapping class labels to their corresponding weights.
        @return: Numpy array of sample weights for the current batch.
        """
        return np.fromiter(
            (class_weights[cls._get_label_item(label)] for label in labels),
            dtype=np.float64,
            count=len(labels),
        )

    @staticmethod
    def _partial_fit(
        classifier: SGDClassifier,
        values: np.ndarray,
        labels: np.ndarray,
        classes: np.ndarray,
        sample_weights: np.ndarray,
        first_batch: bool,
    ) -> None:
        """
        @brief Perform a partial fit on the classifier with the given batch data.
        @param classifier: The incremental classifier to train.
        @param values: The feature values for the current batch.
        @param labels: The target labels for the current batch.
        @param classes: The unique class labels for the entire dataset.
        @param sample_weights: The sample weights for the current batch.
        @param first_batch: A flag indicating if this is the first batch being trained.
        """
        # partial_fit requires the full class list on its first call; subsequent calls do not need it.
        if first_batch:
            classifier.partial_fit(values, labels, classes=classes, sample_weight=sample_weights)
            return
        # Subsequent calls to partial_fit do not require the classes parameter, as the classifier has already been
        # initialized with the full class list.
        classifier.partial_fit(values, labels, sample_weight=sample_weights)

    def _train_classifier(self, context: vds.VoxelTrainingContext) -> SGDClassifier:
        """
        @brief Train the incremental classifier over all batches for each epoch.
        @param context: Batch source, epoch count, preprocessing state, and class metadata.
        @return: Fitted SGD classifier.
        """
        # Logistic loss supports probabilistic binary and multiclass predictions.
        # L2 regularization discourages large coefficients; alpha is an initial value to tune on validation data.
        # Training uses partial_fit: the outer epochs loop controls full data passes.
        # max_iter and tol apply to fit(), not partial_fit(); random_state keeps updates reproducible.
        classifier: SGDClassifier = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            max_iter=1,
            tol=None,
            random_state=self._random_state,
        )
        # partial_fit needs the full class list on its first call only.
        first_batch: bool = True
        # Train the classifier for the specified number of epochs
        for epoch in range(context.epochs):
            print(f"[Segmenter] training epoch {epoch + 1}/{context.epochs} on all training voxel batches")
            # Use a random number generator with a seed based on the epoch for reproducibility
            rng: np.random.Generator = np.random.default_rng(self._random_state + epoch)
            rows_seen_epoch: int = 0
            # Iterate over batches to train the classifier
            for _patient_id, frame in context.batches():
                batch_rows: int = self._train_classifier_batch(
                    classifier,
                    frame,
                    context,
                    rng,
                    first_batch,
                )
                first_batch = False
                rows_seen_epoch += batch_rows
                # Print progress every 10 million rows
                if rows_seen_epoch and rows_seen_epoch % self.TEN_MILLION < batch_rows:
                    print(f"[Segmenter] epoch {epoch + 1}: trained {rows_seen_epoch:,} voxel rows")
            # Validate that at least one row was seen in the current epoch
            if not rows_seen_epoch:
                raise ex.NoTrainingVoxelRowsError()
        return classifier

    def fit(self, batches: vds.VoxelBatchFactory, epochs: int = 1) -> vds.VoxelTrainingResult:
        """
        @brief Fit the voxel classifier from all batches, without collecting them in memory.
        @param batches: Factory returning a fresh iterator overtrain Parquet batches.
        @param epochs: Number of training passes over all voxel rows.
        @return: Training row counts, class counts, and fitted feature names.
        """
        # Validate the number of epochs
        if epochs < 1:
            raise ex.InvalidEpochsError(epochs)
        # Fit the scaler and count classes in a first pass
        scaler, class_counts, feature_columns, rows_seen = self._fit_scaler(batches)
        # Validate that there are at least two classes for training and calculate balanced weights
        classes, class_weights = self._get_classes_and_weights(class_counts)
        context: vds.VoxelTrainingContext = vds.VoxelTrainingContext(
            batches, epochs, scaler, feature_columns, classes, class_weights
        )
        # Train the incremental classifier over all batches for the specified number of epochs
        classifier: SGDClassifier = self._train_classifier(context)
        # Store the fitted scaler, classifier, feature columns, and classes in the instance
        self._scaler = scaler
        self._classifier = classifier
        self._feature_columns = feature_columns
        self._classes = classes
        self._class_counts = class_counts
        return vds.VoxelTrainingResult(
            rows_seen=rows_seen,
            class_counts=class_counts,
            feature_columns=tuple(feature_columns),
        )

    def predict_records(self, records: pd.DataFrame) -> pd.DataFrame:
        """
        @brief Predict mask labels for voxel records while preserving their coordinates.
        @param records: Voxel feature DataFrame produced by VolumeManager or DataLoader.
        @return: Copy of records with a predicted_class column.
        """
        # Validate that the model is fitted and that the records contain the required feature columns
        self._require_fitted()
        # Validate that the records contain the required feature columns
        missing: set[str] = self._get_missing_feature_columns(records)
        # Validate that the records contain the required coordinate columns
        missing_coordinates: set[str] = ds.REQUIRED_COORDINATE_COLUMNS.difference(records.columns)
        # If any required feature or coordinate columns are missing, raise an error with the missing columns
        if missing or missing_coordinates:
            raise ex.VoxelRecordsMissingColumnsError(missing.union(missing_coordinates))
        # Extract feature values from the records and validate that they contain no missing or non-finite values
        values: np.ndarray = self._get_records(records)
        # Validate that the feature values contain no missing or non-finite values
        if not np.isfinite(values).all():
            raise ex.VoxelModelFeaturesError()
        # Predict the class labels for the voxel records using the fitted classifier and scaler
        result: pd.DataFrame = records.copy()
        result[ds.ParamName.PREDICTED] = self._predict_results(values)
        return result

    def _predict_results(self, values: ndarray) -> np.ndarray:
        """
        @brief Predict class labels for voxel feature values.
        @param values: Numpy array of feature values.
        @return: Numpy array of predicted class labels.
        """
        return self._classifier.predict(self._scaler.transform(values))

    def _get_records(self, records: DataFrame) -> ndarray | Any:
        """
        @brief Extract feature values from voxel records.
        @param records: Voxel feature DataFrame produced by VolumeManager or DataLoader.
        @return: Numpy array of feature values."""
        return records[self._feature_columns].to_numpy(dtype=np.float32, copy=False)

    def _get_missing_feature_columns(self, records: pd.DataFrame) -> set[str]:
        """Return fitted model feature columns absent from voxel records."""
        return set(self._feature_columns).difference(records.columns)

    def _update_confusion_matrix(
        self,
        confusion: np.ndarray,
        patient_id: str,
        frame: pd.DataFrame,
    ) -> int:
        """
        @brief Evaluate one patient batch and add its results to the confusion matrix.
        @param confusion: Accumulator indexed by actual class rows and predicted class columns.
        @param patient_id: Patient identifier, used to identify invalid validation labels.
        @param frame: Validation batch containing voxel features and target labels.
        @return: Number of voxel rows added to the matrix.
        """
        # Validate the batch and get its feature values and true target labels.
        values, labels, _ = self._validated_arrays(frame, self._feature_columns)
        # Run inference using the same fitted scaler and classifier used during training.
        predictions: np.ndarray = self._predict_results(values)

        # Map true and predicted labels to matrix indices. self._classes is sorted during fit,
        # which is required by searchsorted for correct label-to-index mapping.
        actual_indices: np.ndarray = np.searchsorted(self._classes, labels)
        predicted_indices: np.ndarray = np.searchsorted(self._classes, predictions)

        # Reject validation labels not observed during training instead of counting them
        # under an incorrect class index.
        if np.any(actual_indices >= len(self._classes)) or not np.array_equal(self._classes[actual_indices], labels):
            raise ex.UnseenVoxelTargetClassError(patient_id)

        # Flatten each (actual, predicted) pair into a single bin index, count all pairs,
        # then reshape the counts back to the confusion matrix's square dimensions.
        confusion += np.bincount(
            actual_indices * len(self._classes) + predicted_indices,
            minlength=len(self._classes) ** 2,
        ).reshape(confusion.shape)
        return len(labels)

    def evaluate(self, batches: vds.VoxelBatchFactory) -> vds.VoxelValidationResult:
        """
        @brief Evaluate all voxel rows from a held-out split using a confusion matrix.
        @param batches: Factory returning a fresh iterator over validation batches.
        @return: Voxel counts, accuracy, per-class recall, and confusion matrix.
        """
        # Ensure the model is fitted before evaluation
        self._require_fitted()
        # Initialize confusion matrix and row counter
        confusion: np.ndarray = self.empty_confusion_matrix()
        rows_seen: int = 0
        # Iterate over batches to evaluate predictions and update the confusion matrix
        for patient_id, frame in batches():
            rows_seen += self._update_confusion_matrix(confusion, patient_id, frame)
        # Validate that at least one row was seen during evaluation
        if 0 == rows_seen:
            raise ex.NoValidationVoxelRowsError()
        # Convert the class labels to strings for the validation result
        classes_tuple: tuple[str, ...] = tuple(str(label) for label in self._classes)
        # Convert the confusion matrix to a tuple of tuples for the validation result
        confusion_tuple: tuple = tuple(tuple(int(value) for value in row) for row in confusion)
        return vds.VoxelValidationResult(
            voxel_rows=rows_seen,
            classes=classes_tuple,
            confusion_matrix=confusion_tuple,
        )

    def empty_confusion_matrix(self) -> ndarray:
        """
        @brief Return a confusion matrix initialized to zeros.
        @return: A square numpy array of zeros with dimensions equal to the number of classes.
        """
        num_classes: int = len(self._classes)
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    def save(self, path: str | Path) -> Path:
        """
        @brief Persist the fitted classifier and its feature schema.
        @param path: Destination file path; its parent directory must already exist.
        @return: Path of the saved model file.
        @throws VoxelSegmenterNotFittedError: If the segmenter has not been fitted.
        """
        self._require_fitted()
        output_path: Path = Path(path)
        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """
        @brief Load a previously saved fitted VoxelSegmenter.
        @param path: Path to the serialized model file.
        @return: The loaded and fitted voxel segmenter.
        @throws InvalidVoxelSegmenterFileError: If the file contains a different object type.
        @throws VoxelSegmenterNotFittedError: If the loaded segmenter is not fitted.
        """
        model: object = joblib.load(path)
        if not isinstance(model, cls):
            raise ex.InvalidVoxelSegmenterFileError(str(path), cls.__name__)
        model._require_fitted()
        return model
