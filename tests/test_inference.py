import tempfile
import unittest
from pathlib import Path
import torch
from generate import generate, load_model, filter_scores
from model import LSTMModel


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = LSTMModel(3, 4, 8, 2, dropout=0).eval()
        self.vocab = ["a", "b", " "]

    def test_incremental_matches_full_context(self):
        x = torch.tensor([[0, 1, 2, 0, 1]])
        with torch.inference_mode():
            full, _ = self.model(x)
            _, hidden = self.model(x[:, :3])
            for i in range(3, x.shape[1]):
                incremental, hidden = self.model(x[:, i:i+1], hidden)
        torch.testing.assert_close(full, incremental, atol=1e-6, rtol=1e-5)

    def test_prompt_processed_once(self):
        lengths = []
        hook = self.model.register_forward_pre_hook(lambda m, args: lengths.append(args[0].shape[1]))
        text = generate(self.model, self.vocab, "ab ", length=4)
        hook.remove()
        self.assertEqual(lengths, [3, 1, 1, 1])
        self.assertEqual(len(text), 7)
        self.assertTrue(text.startswith("ab "))

    def test_original_checkpoint_roundtrip(self):
        checkpoint = dict(model_state=self.model.state_dict(),
                          char2idx={c: i for i, c in enumerate(self.vocab)},
                          idx2char=dict(enumerate(self.vocab)), vocab_size=3, seq_length=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            torch.save(checkpoint, path)
            loaded, vocab = load_model(path, torch.device("cpu"))
            x = torch.tensor([[0, 1]])
            torch.testing.assert_close(self.model(x)[0], loaded(x)[0])
            self.assertEqual(vocab, self.vocab)

    def test_seed_length_and_invalid_arguments(self):
        torch.manual_seed(7)
        first = generate(self.model, self.vocab, "a", length=20)
        torch.manual_seed(7)
        self.assertEqual(first, generate(self.model, self.vocab, "a", length=20))
        self.assertEqual(generate(self.model, self.vocab, "ab", length=0), "ab")
        for kwargs in [dict(temperature=0), dict(temperature=float("nan")),
                       dict(length=-1), dict(top_k=-1), dict(top_p=0),
                       dict(top_p=1.1), dict(top_p=float("nan"))]:
            with self.assertRaises(ValueError):
                generate(self.model, self.vocab, "a", **kwargs)
        with self.assertRaises(ValueError):
            generate(self.model, self.vocab, "z")


    def test_nucleus_keeps_crossing_token_in_original_order(self):
        # Sorted probabilities are 0.60, 0.25, 0.10, 0.05.
        scores = torch.tensor([[0.10, 0.60, 0.05, 0.25]]).log()
        filtered = filter_scores(scores, top_p=0.8)
        self.assertEqual(torch.isfinite(filtered).tolist(), [[False, True, False, True]])
        probs = torch.softmax(filtered, dim=-1)
        torch.testing.assert_close(probs, torch.tensor([[0, 0.60/0.85, 0, 0.25/0.85]]))
        self.assertTrue(torch.isfinite(scores).all())

    def test_small_nucleus_always_retains_one_token(self):
        scores = torch.zeros(1, 3)
        filtered = filter_scores(scores, top_p=0.001)
        self.assertEqual(int(torch.isfinite(filtered).sum()), 1)
        self.assertAlmostEqual(torch.softmax(filtered, dim=-1).sum().item(), 1)

    def test_top_p_disabled_and_top_k_composition(self):
        scores = torch.tensor([[0.10, 0.60, 0.05, 0.25]]).log()
        torch.testing.assert_close(filter_scores(scores, top_p=1), scores)
        filtered = filter_scores(scores, top_k=2, top_p=0.65)
        self.assertEqual(torch.isfinite(filtered).tolist(), [[False, True, False, False]])

    def test_top_p_one_preserves_previous_sample(self):
        torch.manual_seed(9)
        old = generate(self.model, self.vocab, "ab", length=30)
        torch.manual_seed(9)
        self.assertEqual(old, generate(self.model, self.vocab, "ab", length=30, top_p=1))

    def test_zero_length_does_not_run_model(self):
        calls = []
        hook = self.model.register_forward_pre_hook(lambda *args: calls.append(True))
        try:
            self.assertEqual(generate(self.model, self.vocab, "ab", length=0), "ab")
        finally:
            hook.remove()
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
