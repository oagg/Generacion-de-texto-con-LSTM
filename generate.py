"""Prime the recurrent state once, then feed one new character per step."""
import argparse
import math
import torch
from model import LSTMModel, select_device


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model_config" in checkpoint:
        config = checkpoint["model_config"]
        vocab = checkpoint["vocab"]
    else:
        # Original notebook checkpoint: infer dimensions from stored tensors.
        state = checkpoint["model_state"]
        layers = sum(key.startswith("lstm.weight_ih_l") for key in state)
        config = dict(vocab_size=state["embedding.weight"].shape[0],
                      embed_dim=state["embedding.weight"].shape[1],
                      hidden_size=state["lstm.weight_hh_l0"].shape[1],
                      num_layers=layers, dropout=0.3)
        vocab = [checkpoint["idx2char"][i] for i in range(config["vocab_size"])]
    model = LSTMModel(**config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab


def filter_scores(scores, top_k=0, top_p=1.0):
    """Apply top-k, then retain the smallest nucleus reaching top_p mass.

    Keep the token crossing the threshold, and always retain at least one.
    Probabilities for top-p are normalized after applying top-k.
    """
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite and in (0, 1]")
    if top_k:
        threshold = torch.topk(scores, min(top_k, scores.shape[-1])).values[:, -1:]
        scores = scores.masked_fill(scores < threshold, -torch.inf)
    if top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        # Shift to include the first token whose cumulative mass exceeds p.
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        mask = torch.zeros_like(remove).scatter(1, indices, remove)
        scores = scores.masked_fill(mask, -torch.inf)
    return scores


@torch.inference_mode()
def generate(model, vocab, prompt, length=400, temperature=0.8, top_k=0, top_p=1.0):
    if not prompt or length < 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Require a nonempty prompt, length >= 0, finite temperature > 0")
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite and in (0, 1]")
    lookup = {ch: i for i, ch in enumerate(vocab)}
    unknown = set(prompt) - lookup.keys()
    if unknown:
        raise ValueError(f"Prompt contains characters outside the vocabulary: {sorted(unknown)!r}")
    if length == 0:
        return prompt
    model.eval()
    device = next(model.parameters()).device
    x = torch.tensor([[lookup[ch] for ch in prompt]], device=device)
    logits, hidden = model(x)
    result = list(prompt)
    for step in range(length):
        scores = logits.float() / temperature
        if "<UNK>" in lookup:
            scores[:, lookup["<UNK>"]] = -torch.inf
        scores = filter_scores(scores, top_k=top_k, top_p=top_p)
        token = torch.multinomial(torch.softmax(scores, dim=-1), 1)
        result.append(vocab[token.item()])
        if step + 1 < length:
            logits, hidden = model(token, hidden)
    return "".join(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="modelo_texto.pt")
    p.add_argument("--prompt", default="En un lugar de la Mancha")
    p.add_argument("--length", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0,
                   help="Nucleus probability threshold in (0, 1]; 1 disables filtering")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = p.parse_args()
    model, vocab = load_model(args.checkpoint, select_device(args.device))
    # Seed sampling after model construction, as in notebook/comparison tools.
    torch.manual_seed(args.seed)
    print(generate(model, vocab, args.prompt, args.length, args.temperature, args.top_k, args.top_p))


if __name__ == "__main__":
    main()
