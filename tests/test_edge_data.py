"""Offline tests of the public prefix loader and fold protocol."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from prototab_edge.data import FlowArchive, load_split, make_split


class TestFlowArchive(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.x = Path(directory.name) / "features.npy"
        self.y = Path(directory.name) / "labels.npy"
        self.raw = np.broadcast_to(np.arange(56, dtype=np.float32), (3, 21, 56)).copy()
        self.raw[1, 3:, 4] = 0
        self.raw[1, :3, 47] = [-1, 0, 5_000_000]
        self.raw[:, 20, :] = np.nan  # Outside the requested prefix.
        np.save(self.x, self.raw)
        np.save(self.y, np.array([0, 1, 0], dtype=np.int32))

    def test_original_column_order_and_padding(self):
        archive = FlowArchive(self.x, self.y)
        self.assertEqual((len(archive), archive.num_classes), (3, 2))
        x, mask, y = archive.read([1, 0, 1])
        self.assertEqual((x.dtype, mask.dtype, y.dtype), (np.float32, np.float32, np.int64))
        self.assertEqual(x.shape, (3, 20, 22))
        self.assertEqual(mask.shape, (3, 1, 1, 20))
        np.testing.assert_array_equal(y, [1, 0, 1])
        np.testing.assert_array_equal(x[0, 0], [
            2, 7, 8, 10, 12, 17, 18, 20, 28, 30, 31, 32,
            33, 34, 35, 36, 37, 44, -1, 48, 55, 54,
        ])
        np.testing.assert_array_equal(x[0, :3, 18], [-1, 0, 1])
        np.testing.assert_array_equal(mask[0, 0, 0], [0] * 3 + [-10000] * 17)
        np.testing.assert_array_equal(mask[1], 0)
        np.testing.assert_array_equal(np.load(self.x), self.raw)

    def test_invalid_window_index_and_values(self):
        with self.assertRaises(ValueError):
            FlowArchive(self.x, self.y, window=50)
        with self.assertRaises(IndexError):
            FlowArchive(self.x, self.y).read([-1])
        for value in (np.inf, np.nan, 70_000):
            self.raw[0, 0, 2] = value
            np.save(self.x, self.raw)
            with self.assertRaises(ValueError):
                FlowArchive(self.x, self.y).read([0])


class TestSplits(unittest.TestCase):
    def test_round_trip_and_three_test_partitions(self):
        labels = np.repeat(np.arange(3), 60)
        tests = []
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fold.npz"
            for fold in range(3):
                split = make_split(labels, fold)
                self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [108, 12, 60])
                np.savez(path, **split)
                stored = load_split(path, len(labels))
                for key, indices in make_split(labels, fold, seed=999).items():
                    np.testing.assert_array_equal(stored[key], indices)
                tests.append(stored["test"])
        np.testing.assert_array_equal(np.sort(np.concatenate(tests)), np.arange(len(labels)))

    def test_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fold.npz"
            np.savez(path, train=[1, 2], val=[0], test=[2])
            with self.assertRaises(ValueError):
                load_split(path, 4)


if __name__ == "__main__":
    unittest.main()
