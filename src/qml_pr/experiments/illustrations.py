"""Render publication figures from an existing dataset and circuit run."""
from pathlib import Path

import matplotlib.pyplot as plt

from ..common import read_json
from .core import COLORS
from .quantum import variant


def render(dataset_run, ablation_run, xor_run, destination):
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    quality = read_json(Path(dataset_run) / "quality.json")
    resources = read_json(Path(ablation_run) / "circuits.json")

    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 2.4), layout="constrained")
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    for x, text in zip((.1, .30, .50, .70, .90),
                       (f"{quality['real_prs']} PR\n{quality['final_labels_verified']} etiquetas",
                        "Título y descripción", "TF-IDF de ajuste", "SVD y escalado", "ANN o QNN")):
        ax.text(x, .5, text, color="white", ha="center", va="center",
                bbox={"boxstyle": "round,pad=.65", "facecolor": COLORS["QNN"], "edgecolor": "none"})
    for x in (.2, .4, .6, .8):
        ax.annotate("", xy=(x+.022, .5), xytext=(x-.022, .5),
                    arrowprops={"arrowstyle": "->", "color": COLORS["reference"]})
    save(fig, "pipeline")

    for name, reference in resources.items():
        spec = variant(name[-1])
        if spec.resources() != reference:
            raise ValueError("El circuito actual difiere de los recursos archivados.")
        save(spec.circuit.draw(output="mpl", fold=-1), name)
    xor_spec = variant("D")
    if (Path(xor_run) / "circuit.txt").read_text() != str(xor_spec.circuit.draw()):
        raise ValueError("El circuito XOR actual difiere del circuito archivado.")
    save(xor_spec.circuit.draw(output="mpl", fold=-1), "xor_qnn")
