"""Teacher-forced fixed-context NLL on explicitly supplied external text.

Each prediction resets hidden state, matching the original training objective.
This evaluates the raw model, without temperature or sampling filters.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from experiment_utils import environment, file_sha256, save_json
from generate import load_model
from model import select_device


class EvaluationWindows(Dataset):
    """Views into a single token tensor; no materialized overlapping windows."""
    def __init__(self, tokens, context):
        if context < 1 or len(tokens) <= context:
            raise ValueError("Require context >= 1 and more characters than context")
        self.tokens, self.context = tokens, context

    def __len__(self):
        return len(self.tokens) - self.context

    def __getitem__(self, index):
        return self.tokens[index:index+self.context], self.tokens[index+self.context]


@torch.inference_mode()
def evaluate_text(model, vocab, text, context=100, batch_size=128):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    lookup = {ch: i for i, ch in enumerate(vocab)}
    unknown = Counter(ch for ch in text if ch not in lookup)
    if unknown:
        raise ValueError(f"External text contains out-of-vocabulary characters: {dict(unknown)!r}. "
                         "No characters were removed or replaced.")
    tokens = torch.tensor([lookup[ch] for ch in text], dtype=torch.long)
    dataset = EvaluationWindows(tokens, context)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    device = next(model.parameters()).device
    model.eval()
    total_loss = 0.
    for x, target in loader:
        logits, _ = model(x.to(device))  # hidden=None for every independent context.
        total_loss += torch.nn.functional.cross_entropy(
            logits.float(), target.to(device), reduction="sum").item()
    nll = total_loss / len(dataset)
    return {
        "protocol": "fixed_context_next_character_teacher_forcing",
        "context_characters": context,
        "total_characters": len(text),
        "predicted_characters": len(dataset),
        "warmup_characters_not_scored": context,
        "unknown_characters": 0,
        "mean_nll_nats": nll,
        "bits_per_character": nll / math.log(2),
        "perplexity": math.exp(nll) if nll < 709 else None,
    }


def check_external_text(text, training_text):
    if not text:
        raise ValueError("External text is empty")
    if text in training_text:
        raise ValueError("Text is contained in the training corpus; this is not unseen evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="modelo_texto.pt")
    parser.add_argument("--text", required=True, help="External UTF-8 text; never the training corpus")
    parser.add_argument("--source", required=True, help="Document provenance, author/source, edition or collection")
    parser.add_argument("--confirm-unseen", action="store_true", help="Attest this text was not used for training")
    parser.add_argument("--training-text", default="donquijote.txt")
    parser.add_argument("--context", type=int, help="Defaults to seq_length recorded in the checkpoint")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", default="reports/external-evaluation-local.json")
    args = parser.parse_args()
    if not args.confirm_unseen or not args.source.strip():
        parser.error("Provide provenance in --source and explicitly pass --confirm-unseen")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if Path(args.output).exists():
        parser.error("Output exists; choose a new --output filename")
    # Preserve exact decoded text, including its newline convention.
    text = Path(args.text).read_bytes().decode("utf-8")
    training_text = Path(args.training_text).read_bytes().decode("utf-8")
    check_external_text(text, training_text)
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    model, vocab = load_model(args.checkpoint, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    context = args.context if args.context is not None else checkpoint.get("seq_length", 100)
    report = {
        "checkpoint": Path(args.checkpoint).name,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "text_sha256": file_sha256(args.text),
        "training_text_sha256": file_sha256(args.training_text),
        "source": args.source,
        "external_text_attested_by_operator": True,
        "contamination_check": "Exact substring check only; cannot establish absence of all training overlap.",
        "environment": environment(device),
        "metrics": evaluate_text(model, vocab, text, context, args.batch_size),
    }
    save_json(args.output, report)
    print(json.dumps(report["metrics"], indent=2, allow_nan=False))
    print(f"Saved external evaluation to {args.output}")


if __name__ == "__main__":
    main()
