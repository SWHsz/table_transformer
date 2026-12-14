"""Exercise the train and evaluate commands with synthetic packet tables."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from prototab_edge.train import main, metrics


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        x = np.random.default_rng(42).normal(size=(60, 3, 56)).astype(np.float32)
        x[:, :, 4] = [1, 2, -1]
        np.save(self.root / "x.npy", x)
        np.save(self.root / "y.npy", np.arange(len(x)) % 2)
        self.args = ["--features", str(self.root / "x.npy"), "--labels", str(self.root / "y.npy"),
                     "--window", "3", "--device", "cpu", "--batch-size", "16", "--epochs", "1"]

    def test_macro_f1_includes_empty_classes(self):
        y = np.array([0, 0, 1])
        score = metrics(y, np.array([0, 0, 0]), 3)
        self.assertAlmostEqual(score["accuracy"], 2 / 3)
        self.assertAlmostEqual(score["macro_f1"], 0.8 / 3)

    def test_fit_select_reload_and_predict(self):
        run = self.root / "fit"
        check = self.root / "check"
        main(self.args + ["--epochs", "6", "--out", str(run), "--preload"])
        info = json.loads((run / "result.json").read_text())
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
        self.assertEqual(len(history), 6)
        self.assertEqual(info["best_epoch"], max(history, key=lambda r: r["val"]["macro_f1"])["epoch"])
        np.testing.assert_allclose([r["lr"] for r in history[:5]], np.arange(1, 6) * 6e-5)
        self.assertLess(history[-1]["lr"], history[-2]["lr"])
        main(self.args + ["--out", str(check), "--checkpoint", str(run / "best.pt"),
                          "--split", str(run / "split.npz")])
        self.assertFalse((check / "best.pt").exists())
        self.assertEqual(json.loads((check / "result.json").read_text())["test"], info["test"])
        with np.load(run / "test.npz") as original, np.load(check / "test.npz") as reloaded:
            for key in ("ids", "y", "pred"):
                np.testing.assert_array_equal(original[key], reloaded[key])

    def test_three_folds(self):
        out = self.root / "cv"
        main(self.args + ["--fold", "all", "--out", str(out)])
        summary = json.loads((out / "summary.json").read_text())
        scores, ids = [], []
        for i in range(3):
            fold = out / f"fold{i}"
            scores.append(json.loads((fold / "result.json").read_text())["test"]["macro_f1"])
            with np.load(fold / "test.npz") as predictions:
                ids.extend(predictions["ids"])
        np.testing.assert_array_equal(sorted(ids), np.arange(60))
        self.assertAlmostEqual(summary["macro_f1"]["mean"], np.mean(scores))
        self.assertAlmostEqual(summary["macro_f1"]["std"], np.std(scores, ddof=1))


if __name__ == "__main__":
    unittest.main()
