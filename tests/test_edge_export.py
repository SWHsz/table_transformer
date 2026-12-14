"""Synthetic tests for static graph exports, with optional backend checks."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from prototab_edge.export import export_model
from prototab_edge.model import ProtoTabEdge


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(999)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "weights.pt"
        self.model = ProtoTabEdge().eval()
        torch.save(self.model.state_dict(), self.checkpoint)

    def test_rejects_incompatible_weights(self):
        output = self.root / "invalid.onnx"
        state = self.model.state_dict()
        del state["embedding.field"]
        torch.save(state, self.checkpoint)
        with self.assertRaisesRegex(RuntimeError, "embedding.field"):
            export_model(self.checkpoint, output)
        self.assertFalse(output.exists())

    def test_rejects_overwrite_and_invalid_options(self):
        output = self.root / "existing.onnx"
        output.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            export_model(self.checkpoint, output)
        self.assertEqual(output.read_bytes(), b"original")
        with self.assertRaises(ValueError):
            export_model(self.checkpoint, self.root / "model.mlpackage", precision="fp32")
        with self.assertRaises(ValueError):
            export_model(self.checkpoint, self.root / "model.onnx", batch_size=0)

    @unittest.skipUnless(find_spec("onnx"), "Requires onnx")
    def test_onnx(self):
        import onnx

        x = torch.randn(2, 20, 22)
        mask = torch.zeros(2, 1, 1, 20)
        mask[1, ..., 5:] = -10000
        with torch.no_grad():
            reference = self.model(x, mask)
        for precision in ("fp32", "fp16"):
            with self.subTest(precision=precision):
                output = self.root / f"{precision}.onnx"
                report = export_model(self.checkpoint, output, batch_size=2, precision=precision)
                self.assertEqual(report["max_rank"], 4)
                self.assertEqual(report["parameters"], 1_755_314)
                graph = onnx.load(output)
                self.assertEqual(graph.opset_import[0].version, 17)
                self.assertEqual([v.name for v in graph.graph.input], ["x", "attn_mask"])
                self.assertEqual([v.name for v in graph.graph.output], ["logits"])
                if find_spec("onnxruntime"):
                    import onnxruntime as ort

                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    session = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
                    dtype = torch.float16 if precision == "fp16" else torch.float32
                    inputs = {"x": x.to(dtype).numpy(), "attn_mask": mask.to(dtype).numpy()}
                    logits = torch.from_numpy(session.run(["logits"], inputs)[0]).float()
                    tol = 0.005 if precision == "fp16" else 1e-5
                    torch.testing.assert_close(logits, reference, atol=tol, rtol=tol)

    @unittest.skipUnless(find_spec("coremltools"), "Requires coremltools")
    def test_coreml(self):
        output = self.root / "model.mlpackage"
        report = export_model(self.checkpoint, output)
        self.assertEqual(report["max_rank"], 4)
        self.assertEqual(report["target"], "iOS18")
        self.assertEqual(report["signature"]["logits"], [1, 41])
        self.assertTrue((output / "Manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
