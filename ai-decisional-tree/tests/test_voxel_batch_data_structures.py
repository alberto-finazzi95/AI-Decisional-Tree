import unittest

import pandas as pd
from src.classifier.voxel_segmenter.data_structures import VoxelBatchFactory, VoxelBatchIterator


class VoxelBatchDataStructureTests(unittest.TestCase):
    """Test the typed iterator and repeatable batch factory."""

    def test_iterator_yields_patient_and_dataframe_pairs(self):
        frame = pd.DataFrame({"value": [1]})
        iterator = VoxelBatchIterator(iter([("patient-1", frame)]))

        patient_id, batch = next(iterator)

        self.assertEqual(patient_id, "patient-1")
        pd.testing.assert_frame_equal(batch, frame)
        with self.assertRaises(StopIteration):
            next(iterator)

    def test_factory_returns_a_fresh_iterator_for_each_pass(self):
        frame = pd.DataFrame({"value": [1]})
        factory = VoxelBatchFactory(lambda: iter([("patient-1", frame)]))

        first = factory()
        second = factory()

        self.assertIsInstance(first, VoxelBatchIterator)
        self.assertIsNot(first, second)
        self.assertEqual(next(first)[0], "patient-1")
        self.assertEqual(next(second)[0], "patient-1")

    def test_iterator_rejects_malformed_batch_types(self):
        iterator = VoxelBatchIterator(iter([(123, pd.DataFrame())]))

        with self.assertRaisesRegex(TypeError, "patient ID must be a string"):
            next(iterator)

    def test_factory_requires_a_callable(self):
        with self.assertRaisesRegex(TypeError, "must be callable"):
            VoxelBatchFactory(None)


if __name__ == "__main__":
    unittest.main()
