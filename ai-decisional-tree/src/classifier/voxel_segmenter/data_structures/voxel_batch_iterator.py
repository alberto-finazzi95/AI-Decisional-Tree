"""
@brief Define a typed iterator over patient voxel batches.
"""

from collections.abc import Iterator
from typing import Self

import pandas as pd

import src.classifier.voxel_segmenter.exceptions as ex


class VoxelBatchIterator(Iterator[tuple[str, pd.DataFrame]]):
    """Iterate through batches as ``(patient_id, voxel_dataframe)`` pairs."""

    def __init__(self, batches: Iterator[tuple[str, pd.DataFrame]]):
        self._batches = iter(batches)

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> tuple[str, pd.DataFrame]:
        patient_id, frame = next(self._batches)
        if not isinstance(patient_id, str):
            raise ex.InvalidVoxelIdBatchError()
        if not isinstance(frame, pd.DataFrame):
            raise ex.InvalidVoxelDataBatchError()
        return patient_id, frame
