"""Compare prompts/seeds/temperatures without changing checkpoint weights."""
import argparse
from itertools import product
from pathlib import Path
import torch
from experiment_utils import environment, file_sha256, save_json
from generate import generate, load_model
from model import select_device


def describe_text(text):
    """Descriptive character metrics, never a measure of grammatical quality."""
    trigrams = [text[i:i+3] for i in range(max(0, len(text)-2))]
    longest = current = 0
    previous = None
    for ch in text:
        current = current + 1 if ch == previous else 1
        longest = max(longest, current)
        previous = ch
    return {
        "new_characters": len(text),
        "distinct_character_trigram_ratio": len(set(trigrams))/len(trigrams) if trigrams else None,
        "longest_identical_character_run": longest,
    }


def compare(model, vocab, prompts, seeds, temperatures, length=200, top_p=.9, top_k=0):
    results = []
    for prompt, seed, temperature in product(prompts, seeds, temperatures):
        torch.manual_seed(seed)
        text = generate(model, vocab, prompt, length, temperature, top_k, top_p)
        results.append({
            "prompt": prompt, "seed": seed, "temperature": temperature,
            "top_p": top_p, "top_k": top_k, "length": length,
            "text": text, "descriptive_metrics": describe_text(text[len(prompt):]),
        })
    return results


def render_markdown(report):
    lines = ["# Comparación de muestreo", "",
             "Muestras del checkpoint original; no hubo entrenamiento ni selección automática de un ganador.",
             "Las métricas describen variedad de caracteres y repeticiones; no miden gramática o significado.", "",
             f"Checkpoint SHA256: `{report['checkpoint_sha256']}`", "",
             f"Entorno: Python {report['environment']['python']}, PyTorch {report['environment']['torch']}, "
             f"dispositivo {report['environment']['device']}.", "",
             "| Muestra | Temperatura | Top-p | Semilla | Trigramas distintos | Racha idéntica máxima |",
             "|---|---|---|---|---|---|"]
    for index, row in enumerate(report["samples"], start=1):
        metrics = row["descriptive_metrics"]
        ratio = metrics["distinct_character_trigram_ratio"]
        ratio = f"{ratio:.3f}" if ratio is not None else "n/a"
        lines.append(f"| {index} | {row['temperature']} | {row['top_p']} | {row['seed']} | "
                     f"{ratio} | {metrics['longest_identical_character_run']} |")
    for index, row in enumerate(report["samples"], start=1):
        lines.extend(["", f"## Muestra {index}", "",
                      f"Prompt: {row['prompt']} · T={row['temperature']} · top-p={row['top_p']} · "
                      f"top-k={row['top_k']} · semilla={row['seed']}", ""])
        # Block quotes separate samples; escape raw HTML in generated content.
        import html
        lines.extend(("> " + html.escape(line)).rstrip() for line in row["text"].splitlines())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="modelo_texto.pt")
    parser.add_argument("--prompts", nargs="+", default=["En un lugar de la Mancha", "Sancho Panza dijo", "La noche"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 42, 123])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[.6, .8, 1.])
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--top-p", type=float, default=.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", default="reports/sampling-local.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() or output.with_suffix(".md").exists():
        parser.error("Output already exists; choose a new --output filename")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    model, vocab = load_model(args.checkpoint, device)
    report = {
        "checkpoint": Path(args.checkpoint).name,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "environment": environment(device),
        "interpretation": "Descriptive comparison only; not a ranking of linguistic quality.",
        "samples": compare(model, vocab, args.prompts, args.seeds, args.temperatures,
                           args.length, args.top_p, args.top_k),
    }
    save_json(output, report)
    with output.with_suffix(".md").open("x", encoding="utf-8") as stream:
        stream.write(render_markdown(report))
    print(f"Saved {len(report['samples'])} samples to {output} and {output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
