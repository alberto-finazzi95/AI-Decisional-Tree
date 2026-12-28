import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from src.classifier import VoxelSegmenter


class VoxelSegmenterTests(unittest.TestCase):
    """Verify incremental voxel training, validation, inference, and persistence."""

    @staticmethod
    def make_batch(offset: float = 0.0) -> pd.DataFrame:
        labels = np.tile([0, 1], 40)
        return pd.DataFrame(
            {
                "metadata_x": np.arange(len(labels)) % 5,
                "metadata_y": np.arange(len(labels)) % 7,
                "metadata_z": np.arange(len(labels)) % 3,
                "metadata_z_norm": np.linspace(0, 1, len(labels)),
                "stat_local_mean_3d": labels.astype(float) * 2 + offset,
                "stat_local_std_3d": labels.astype(float) + 0.5,
                "pixel_x_0_y_0_z_0": labels.astype(float) * 3 + offset,
                "target_class": labels,
            }
        )

    def test_fit_excludes_coordinates_and_evaluates_all_batches(self):
        batches = [("patient-a", self.make_batch()), ("patient-b", self.make_batch(0.1))]
        segmenter = VoxelSegmenter(random_state=7)

        training = segmenter.fit(lambda: iter(batches))
        metrics = segmenter.evaluate(lambda: iter([("patient-val", self.make_batch(0.2))]))

        self.assertEqual(training.rows_seen, 160)
        self.assertEqual(metrics.voxel_rows, 80)
        self.assertEqual(segmenter.classes, {0, 1})
        self.assertNotIn("metadata_x", segmenter.feature_columns)
        self.assertNotIn("metadata_z_norm", segmenter.feature_columns)

    def test_predict_preserves_coordinates_without_using_target(self):
        segmenter = VoxelSegmenter(random_state=7)
        batch = self.make_batch()
        segmenter.fit(lambda: iter([("patient-a", batch)]))
        inference_records = batch.drop(columns=["target_class"])

        predictions = segmenter.predict_records(inference_records)

        self.assertTrue({"metadata_x", "metadata_y", "metadata_z", "predicted_class"}.issubset(predictions.columns))
        self.assertNotIn("target_class", predictions.columns)

    def test_model_can_be_saved_and_loaded(self):
        segmenter = VoxelSegmenter(random_state=7)
        segmenter.fit(lambda: iter([("patient-a", self.make_batch())]))
        inference_records = self.make_batch().drop(columns=["target_class"])

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "models" / "segmenter.joblib"
            model_path.parent.mkdir()
            segmenter.save(model_path)
            restored = VoxelSegmenter.load(model_path)

        pd.testing.assert_frame_equal(
            segmenter.predict_records(inference_records),
            restored.predict_records(inference_records),
        )

    def test_batch_without_coordinates_fails_explicitly(self):
        segmenter = VoxelSegmenter()
        batch = self.make_batch().drop(columns=["metadata_y"])

        with self.assertRaisesRegex(ValueError, "metadata_y"):
            segmenter.fit(lambda: iter([("patient-a", batch)]))


if __name__ == "__main__":
    unittest.main()
