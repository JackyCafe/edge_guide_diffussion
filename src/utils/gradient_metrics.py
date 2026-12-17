"""Read-only gradient diagnostics for Stage 1."""

import csv
import math
from itertools import combinations

import torch


def _norm(grads, device):
    total = torch.zeros((), device=device, dtype=torch.float32)
    for grad in grads:
        if grad is not None:
            total += grad.detach().float().square().sum()
    return total.sqrt().item()


def parameter_gradient_norm(parameters):
    params = tuple(parameters)
    return _norm((p.grad for p in params), params[0].device) if params else 0.0


def compute_loss_gradient_stats(model, losses, weights, cosine_similarity=True):
    """Measure unscaled gradients without writing parameter .grad buffers."""
    params = tuple(p for p in model.parameters() if p.requires_grad)
    device = params[0].device
    stats = {}
    vectors = {}
    norms = {}
    for name, loss in losses.items():
        grads = (None,) * len(params)
        if loss.requires_grad:
            grads = torch.autograd.grad(
                loss, params, retain_graph=True, allow_unused=True
            )
        norm = _norm(grads, device)
        norms[name] = norm
        stats[f"grad_{name}"] = norm
        stats[f"weighted_grad_{name}"] = abs(float(weights[name])) * norm
        if cosine_similarity:
            vectors[name] = tuple(
                g.detach() if g is not None else None for g in grads
            )
    total = sum(stats[f"weighted_grad_{name}"] for name in losses)
    for name in losses:
        stats[f"ratio_{name}"] = (
            stats[f"weighted_grad_{name}"] / total if total > 0 else float("nan")
        )
    for a, b in combinations(losses, 2):
        value = float("nan")
        if cosine_similarity and norms[a] > 0 and norms[b] > 0:
            dot = torch.zeros((), device=device, dtype=torch.float32)
            for ga, gb in zip(vectors[a], vectors[b]):
                if ga is not None and gb is not None:
                    dot += (ga.float() * gb.float()).sum()
            value = max(-1.0, min(1.0, dot.item() / (norms[a] * norms[b])))
        stats[f"cos_{a}_{b}"] = value
    return stats


def average_gradient_stats(records):
    """Mean over sampled batches; undefined cosines remain NaN."""
    result = {}
    for key in records[0]:
        values = [row[key] for row in records if math.isfinite(row[key])]
        result[key] = sum(values) / len(values) if values else float("nan")
    return result


def update_gradient_dashboard(csv_path, output_path):
    """Render an independent dashboard without modifying the loss dashboard."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with open(csv_path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epochs = [int(row["epoch"]) for row in rows]
    fig = Figure(figsize=(13, 8), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    names = ("wbce", "dice", "fm", "adv")

    def plot(ax, key, label):
        values = [float(row.get(key) or "nan") for row in rows]
        if any(math.isfinite(v) for v in values):
            ax.plot(epochs, values, label=label)

    for name in names:
        plot(axes[0, 0], f"grad_{name}", name.upper())
        plot(axes[0, 1], f"weighted_grad_{name}", name.upper())
    plot(axes[0, 1], "total_pre_clip", "Total before clip")
    plot(axes[0, 1], "total_post_clip", "Total after clip")
    for name in names:
        plot(axes[1, 0], f"ratio_{name}", name.upper())
    for a, b in combinations(names, 2):
        plot(axes[1, 1], f"cos_{a}_{b}", f"{a.upper()} / {b.upper()}")
    axes[1, 0].set_ylim(0, 1)
    axes[1, 1].set_ylim(-1.05, 1.05)
    axes[1, 1].axhline(0, color="gray", linestyle="--")
    for ax, title in zip(axes.flat, (
        "Raw Gradient Norm", "Weighted Norm and Clipping",
        "Relative Gradient Norm", "Gradient Cosine Similarity",
    )):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle("Stage 1 - Gradient Diagnostics")
    fig.savefig(output_path, dpi=150)
