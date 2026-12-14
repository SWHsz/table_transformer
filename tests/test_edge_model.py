"""CPU checks for the released model. All inputs are synthetic."""

import unittest

import torch

from prototab_edge import ProtoTabEdge


class EdgeModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(999)
        self.model = ProtoTabEdge().eval()

    def test_model_budget_and_state(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 1_755_314)
        self.assertEqual(self.model.macs(), 34_727_168)
        state = self.model.state_dict()
        self.assertEqual(state["embedding.weight"].shape, (22, 128))
        self.assertEqual(state["field_reduce.0.weight"].shape, (32, 128))
        self.assertEqual(state["project.0.weight"].shape, (192, 704))
        self.assertEqual(state["temporal.3.q_proj.weight"].shape, (192, 192))
        self.assertEqual(state["heads.0.4.weight"].shape, (41, 256))
        self.assertEqual(state["heads.1.4.weight"].shape, (41, 256))
        ProtoTabEdge().load_state_dict(state, strict=True)

    @torch.no_grad()
    def test_padding_matches_shorter_input(self):
        x = torch.randn(2, 20, 22)
        mask = torch.zeros(2, 1, 1, 20)
        mask[0, ..., 8:] = -10000
        mask[1, ...] = -10000
        batched = self.model(x, mask)
        self.assertTrue(torch.isfinite(batched).all())
        short = self.model(x[:1, :8], mask[:1, ..., :8])
        torch.testing.assert_close(batched[:1], short)
        empty = self.model.features(x[1:], mask[1:])
        torch.testing.assert_close(empty, torch.zeros_like(empty))

    def test_only_active_head_and_real_packets_receive_gradients(self):
        self.model.train()
        x = torch.randn(2, 20, 22, requires_grad=True)
        mask = torch.zeros(2, 1, 1, 20)
        mask[:, ..., 10:] = -10000
        self.model(x, mask).square().mean().backward()
        self.assertGreater(x.grad[:, :10].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, 10:].count_nonzero().item(), 0)
        for name, parameter in self.model.named_parameters():
            if name.startswith("heads.0."):
                self.assertIsNone(parameter.grad, name)
            else:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    @torch.no_grad()
    def test_window_resize_preserves_initial_offsets(self):
        for t in (3, 50):
            torch.manual_seed(999)
            model = ProtoTabEdge(window=t).eval()
            shared = min(20, t)
            torch.testing.assert_close(
                model.embedding.time[:shared], self.model.embedding.time[:shared]
            )
            self.assertEqual(model.embedding.time.shape, (t, 128))
            self.assertEqual(model(torch.randn(2, t, 22), torch.zeros(2, 1, 1, t)).shape, (2, 41))

    def test_static_forward_rank(self):
        args = (torch.randn(2, 20, 22), torch.zeros(2, 1, 1, 20))
        exported = torch.export.export(self.model, args, strict=True)
        ranks = [
            node.meta["val"].ndim
            for node in exported.graph_module.graph.nodes
            if isinstance(node.meta.get("val"), torch.Tensor)
        ]
        self.assertEqual(max(ranks), 4)
        torch.testing.assert_close(exported.module()(*args), self.model(*args))


if __name__ == "__main__":
    unittest.main()
