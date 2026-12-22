"""Regenerate README figures from recorded notebook outputs; never trains a model.

Run from repository root: python docs/generate_figures.py
"""
import json
import math
from pathlib import Path
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as DrawingPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#f8fafc", "axes.facecolor": "#f8fafc"})
BLUE, GREEN, ORANGE, INK = "#2563eb", "#0f766e", "#c2410c", "#0f172a"


def architecture():
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.04, .95, "De caracteres a una nueva letra", fontsize=24, weight="bold", color=INK)
    ax.text(.04, .90, "LSTM original · 956.635 parámetros · PyTorch", color="#475569", fontsize=13)

    def box(x, y, w, h, title, body, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                   edgecolor=color, facecolor="white", linewidth=1.6))
        ax.text(x+w/2, y+h*.72, title, ha="center", va="center", color=color, weight="bold", fontsize=13)
        ax.text(x+w/2, y+h*.32, body, ha="center", va="center", color=INK, fontsize=10.5)

    def arrow(a, b, color=BLUE, **kwargs):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15,
                                     linewidth=1.7, color=color, **kwargs))

    box(.04, .64, .19, .16, "Texto → índices", '"En un lugar…"\n[B, L] · 91 caracteres')
    box(.29, .64, .19, .16, "Embedding", "91 → 128 dimensiones\n[B, L, 128] + dropout")
    box(.54, .64, .19, .16, "LSTM · 2 capas", "256 unidades por capa\n[B, L, 256]", GREEN)
    box(.79, .64, .17, .16, "Último paso", "Vector [B, 256]\n+ dropout", GREEN)
    for x1, x2 in [(.23, .29), (.48, .54), (.73, .79)]:
        arrow((x1+.012, .72), (x2-.012, .72))
    box(.79, .32, .17, .16, "Linear", "256 → 91 logits\n[B, 91]", GREEN)
    box(.44, .32, .26, .16, "Distribución", "softmax(logits / T)\nFiltros top-k / top-p", ORANGE)
    box(.08, .32, .26, .16, "Muestreo", "Elegir 1 carácter\nAñadirlo al texto", ORANGE)
    arrow((.875, .628), (.875, .492), GREEN)
    arrow((.778, .40), (.712, .40), GREEN)
    arrow((.428, .40), (.352, .40), ORANGE)
    feedback = DrawingPath([(.21, .308), (.21, .23), (.025, .23),
                            (.025, .56), (.135, .56), (.135, .628)])
    ax.add_patch(FancyArrowPatch(path=feedback, arrowstyle="-|>",
                                mutation_scale=15, linewidth=1.7,
                                color=GREEN, linestyle="--"))
    ax.text(.43, .15, "Siguiente paso: solo el carácter nuevo + estado (h, c)",
            ha="center", color=GREEN, fontsize=12, weight="bold")
    ax.text(.04, .05, "B = tamaño del batch · L = longitud de secuencia (100 al entrenar)\n"
            "Dropout p=0,3: activo al entrenar; desactivado en evaluación e inferencia.",
            color="#475569", fontsize=10.5)
    fig.savefig(OUT / "architecture.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def temperature():
    logits = [2.6, 1.9, 1.1, .4, -.2]
    labels = ["a", "e", "espacio", "r", "."]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for j, (temp, color) in enumerate([(.6, BLUE), (1., GREEN), (1.3, ORANGE)]):
        weights = [math.exp((z-max(logits))/temp) for z in logits]
        probs = [w/sum(weights) for w in weights]
        ax.bar([i+(j-1)*.24 for i in range(5)], probs, width=.23,
               label=f"T = {temp:g}", color=color)
    ax.set_xticks(range(5), labels)
    ax.set(ylabel="Probabilidad del siguiente carácter", ylim=(0, .85))
    ax.set_title("Temperatura: la misma predicción, distinta distribución", loc="left", weight="bold", pad=18)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.text(.02, .01, "Ejemplo didáctico con logits ficticios [2,6; 1,9; 1,1; 0,4; −0,2]. Sin top-k ni top-p.",
             fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(OUT / "temperature.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def training_loss():
    notebook = json.loads((ROOT / "main.ipynb").read_text())
    recorded = "\n".join("".join(out.get("text", []))
                          for cell in notebook["cells"] for out in cell.get("outputs", []))
    rows = re.findall(r"Época (\d+)/\d+ \| Pérdida: ([\d.]+) \| LR: ([\d.]+)", recorded)
    if len(rows) != 30:
        raise ValueError("Expected the 30 original recorded epochs; no synthetic fallback")
    epochs, loss = [int(r[0]) for r in rows], [float(r[1]) for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(epochs, loss, "o-", color=BLUE, markersize=4, linewidth=2)
    ax.set(xlabel="Época", ylabel="Pérdida media de entrenamiento (CrossEntropy)", xticks=[1, 5, 10, 15, 20, 25, 30])
    ax.set_title("Entrenamiento original: 1,6809 → 1,4182", loc="left", weight="bold", pad=18)
    ax.grid(alpha=.15)
    for previous, current in zip(rows, rows[1:]):
        if previous[2] != current[2]:
            ax.axvline(int(current[0]), color=ORANGE, linestyle="--", alpha=.6)
    fig.text(.02, .01, "Fuente: salidas guardadas en main.ipynb. Líneas: cambio de LR registrado. No hay curva de validación.",
             fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(OUT / "training_loss.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    temperature()
    training_loss()
    print(f"Three figures generated in {OUT}")
