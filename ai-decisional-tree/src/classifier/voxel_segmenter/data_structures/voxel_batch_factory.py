"""
@brief Define a reusable factory that creates fresh voxel batch iterators.
"""

from collections.abc import Callable, Iterator

import pandas as pd

import src.classifier.voxel_segmenter.data_structures as ds
import src.classifier.voxel_segmenter.exceptions as ex


class VoxelBatchFactory:
    """@brief Create a new patient-tagged voxel batch iterator for each data pass."""

    def __init__(self, iterator_factory: Callable[[], Iterator[tuple[str, pd.DataFrame]]]):
        """
        @brief Initialize the voxel batch factory.
        @param iterator_factory: A callable that returns an iterator over voxel batches.
        """
        if not callable(iterator_factory):
            raise ex.InvalidIteratorFactoryError()
        self._iterator_factory: Callable[[], Iterator[tuple[str, pd.DataFrame]]] = iterator_factory

    def __call__(self) -> ds.VoxelBatchIterator:
        """
        @brief Return a new iterator over voxel batches.
        @return: A fresh iterator over voxel batches.
        """
        batches: Iterator[tuple[str, pd.DataFrame]] = self._iterator_factory()
        if isinstance(batches, ds.VoxelBatchIterator):
            return batches
        return ds.VoxelBatchIterator(batches)
