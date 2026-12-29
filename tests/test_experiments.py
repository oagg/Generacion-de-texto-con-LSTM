import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from compare_sampling import compare, describe_text
from evaluate import EvaluationWindows, check_external_text, evaluate_text
from experiment_utils import save_json
from model import LSTMModel
from prepare_external_text import prepare


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.vocab = ["a", "b", " "]
        self.model = LSTMModel(3, 4, 8, 2, dropout=0).eval()

    def test_evaluation_uniform_model_has_known_loss_and_perplexity(self):
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        metrics = evaluate_text(self.model, self.vocab, "ab ab ab ab", context=3, batch_size=3)
        self.assertEqual(metrics["predicted_characters"], 8)
        self.assertAlmostEqual(metrics["mean_nll_nats"], math.log(3), places=6)
        self.assertAlmostEqual(metrics["bits_per_character"], math.log2(3), places=6)
        self.assertAlmostEqual(metrics["perplexity"], 3, places=5)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_evaluation_weights_incomplete_last_batch_correctly(self):
        text = "ab abba ab a"
        one = evaluate_text(self.model, self.vocab, text, context=3, batch_size=1)
        many = evaluate_text(self.model, self.vocab, text, context=3, batch_size=4)
        self.assertAlmostEqual(one["mean_nll_nats"], many["mean_nll_nats"], places=6)

    def test_evaluation_windows_cover_last_target_and_do_not_cross_bounds(self):
        tokens = torch.tensor([0, 1, 2, 0, 1])
        windows = EvaluationWindows(tokens, context=3)
        self.assertEqual(len(windows), 2)
        torch.testing.assert_close(windows[1][0], torch.tensor([1, 2, 0]))
        self.assertEqual(windows[1][1].item(), 1)

    def test_evaluation_rejects_unknown_characters_and_short_text(self):
        with self.assertRaisesRegex(ValueError, "out-of-vocabulary"):
            evaluate_text(self.model, self.vocab, "ab z", context=2)
        for text, context in [("ab", 2), ("", 1), ("ab", 0)]:
            with self.assertRaises(ValueError):
                evaluate_text(self.model, self.vocab, text, context)

    def test_training_excerpt_is_not_unseen_data(self):
        for text in ["", "ab", "aba"]:
            with self.assertRaises(ValueError):
                check_external_text(text, "aba")
        check_external_text("bbb", "aba")

    def test_comparison_preserves_prompt_and_reproduces_same_grid(self):
        first = compare(self.model, self.vocab, ["ab", "ba"], [7, 42], [.6, 1.], length=12)
        second = compare(self.model, self.vocab, ["ab", "ba"], [7, 42], [.6, 1.], length=12)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)
        for row in first:
            self.assertTrue(row["text"].startswith(row["prompt"]))
            self.assertEqual(row["descriptive_metrics"]["new_characters"], 12)

    def test_descriptive_metrics_do_not_score_prompt(self):
        self.assertEqual(describe_text("aaaa")["longest_identical_character_run"], 4)
        self.assertAlmostEqual(describe_text("aaaa")["distinct_character_trigram_ratio"], .5)
        self.assertIsNone(describe_text("ab")["distinct_character_trigram_ratio"])

    def test_reports_preserve_unicode_and_prevent_overwrite(self):
        report = {"source": "Texto español", "value": 1.25}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            save_json(path, report)
            self.assertEqual(json.loads(path.read_text()), report)
            with self.assertRaises(FileExistsError):
                save_json(path, {})
            with self.assertRaises(ValueError):
                save_json(Path(tmp) / "weights.pt", report)

    def test_external_preparation_records_explicit_transformations(self):
        import hashlib
        raw = "header\r\nPor más que el jinete _iba_ a casa.\r\n".encode("utf-8")
        with patch("prepare_external_text.SOURCE_SHA256", hashlib.sha256(raw).hexdigest()):
            text, manifest = prepare(raw)
        self.assertEqual(text, "Por más que el jinete iba a casa.\n")
        self.assertEqual(manifest["transformations"]["gutenberg_italic_underscores_removed"], 2)
        self.assertEqual(manifest["normalized_sha256"], hashlib.sha256(text.encode()).hexdigest())
        with self.assertRaisesRegex(ValueError, "edition changed"):
            prepare(b"a different edition")


class NotebookIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.cells = json.loads((cls.root / "main.ipynb").read_text())["cells"]

    def test_notebook_has_no_duplicate_model_or_sampling_implementation(self):
        import ast
        for cell in self.cells:
            if cell["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse("".join(cell["source"]))):
                self.assertFalse(isinstance(node, ast.ClassDef) and node.name == "LSTMModel")
                if isinstance(node, ast.FunctionDef) and node.name == "generate_text":
                    self.assertFalse(any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(node)))

    def test_notebook_quick_start_and_wrappers_use_shared_inference(self):
        from generate import generate, load_model
        namespace = {}
        source = ["".join(cell["source"]) for cell in self.cells if cell["cell_type"] == "code"]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(next(s for s in source if "from model import" in s), namespace)
            namespace["device"] = torch.device("cpu")
            # Load original weights without executing preprocessing/training/save cells.
            model, vocab = load_model(self.root / "modelo_texto.pt", torch.device("cpu"))
            namespace.update(model=model, vocab=vocab, idx2char=dict(enumerate(vocab)))
            exec(next(s for s in source if "def generate_text(" in s), namespace)
            exec(next(s for s in source if "def load_and_generate(" in s), namespace)
        prompt = "Sancho Panza dijo"
        torch.manual_seed(42)
        expected = generate(model, vocab, prompt, 20, .6, top_p=.9)
        torch.manual_seed(42)
        self.assertEqual(namespace["generate_text"](model, prompt, 20, .6, top_p=.9), expected)
        # Loading another model initializes parameters; reset the seed after loading
        # for a direct comparison at the loader-wrapper boundary.
        torch.manual_seed(42)
        actual = namespace["load_and_generate"](self.root / "modelo_texto.pt", prompt, 20, .6, top_p=.9)
        torch.manual_seed(42)
        reloaded, reloaded_vocab = load_model(self.root / "modelo_texto.pt", torch.device("cpu"))
        self.assertEqual(actual, generate(reloaded, reloaded_vocab, prompt, 20, .6, top_p=.9))

    def test_actual_quick_start_cell_runs_without_training(self):
        import os
        from model import LSTMModel
        sources = ["".join(c["source"]) for c in self.cells if c["cell_type"] == "code"]
        namespace = {}
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                exec(next(s for s in sources if "from model import" in s), namespace)
                namespace["device"] = torch.device("cpu")
                exec(next(s for s in sources if s.startswith("model, vocab = load_model(")), namespace)
            self.assertIsInstance(namespace["model"], LSTMModel)
            self.assertIn("En un lugar de la Mancha", captured.getvalue())
        finally:
            os.chdir(previous)

    def test_cli_seed_matches_shared_function_after_loading(self):
        import subprocess
        import sys
        from generate import generate, load_model
        prompt = "Sancho Panza dijo"
        model, vocab = load_model(self.root / "modelo_texto.pt", torch.device("cpu"))
        torch.manual_seed(42)
        expected = generate(model, vocab, prompt, 20, .6, top_p=.9)
        result = subprocess.run(
            [sys.executable, "-B", "generate.py", "--device", "cpu", "--prompt", prompt,
             "--length", "20", "--temperature", "0.6", "--top-p", "0.9", "--seed", "42"],
            cwd=self.root, check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout, expected + "\n")


if __name__ == "__main__":
    unittest.main()
