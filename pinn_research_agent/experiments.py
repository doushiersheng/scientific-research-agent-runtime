from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ExperimentMetrics:
    """Summary metrics for the lightweight Poisson PINN-style experiment."""

    epochs: int
    initial_loss: float
    final_loss: float
    relative_l2_error: float
    best_epoch: int
    best_loss: float
    status: str


def run_poisson_pinn_experiment(
    output_dir: str | Path,
    epochs: int = 80,
    learning_rate: float = 0.01,
    collocation_points: int = 32,
    basis_size: int = 1,
) -> dict[str, str | dict[str, float | int | str]]:
    """Run a tiny deterministic PINN-style optimization for a 1D Poisson problem.

    The model is a sine-basis approximation u(x)=sum_k w_k sin(k*pi*x), which
    satisfies zero boundary conditions. It minimizes the residual for
    -u''(x)=pi^2 sin(pi*x), whose exact solution is sin(pi*x).
    """
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "poisson_pinn_loss.jsonl"
    metrics_path = run_dir / "poisson_pinn_metrics.json"

    weights = [0.05] + [0.0 for _ in range(max(0, basis_size - 1))]
    xs = [(i + 1) / (collocation_points + 1) for i in range(collocation_points)]
    initial_loss = None
    best_epoch = 0
    best_loss = float("inf")

    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(epochs + 1):
            loss, gradients = _loss_and_gradients(weights, xs)
            if initial_loss is None:
                initial_loss = loss
            if loss < best_loss:
                best_loss = loss
                best_epoch = epoch

            log_file.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "loss": loss,
                        "weights": weights,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            if epoch < epochs:
                weights = [
                    weight - learning_rate * gradient
                    for weight, gradient in zip(weights, gradients)
                ]

    final_loss, _ = _loss_and_gradients(weights, xs)
    relative_l2_error = _relative_l2_error(weights, xs)
    status = "converged" if final_loss < initial_loss and relative_l2_error < 0.2 else "needs_review"
    metrics = ExperimentMetrics(
        epochs=epochs,
        initial_loss=initial_loss or final_loss,
        final_loss=final_loss,
        relative_l2_error=relative_l2_error,
        best_epoch=best_epoch,
        best_loss=best_loss,
        status=status,
    )
    metrics_path.write_text(
        json.dumps(asdict(metrics), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "metrics": asdict(metrics),
    }


def _loss_and_gradients(weights: list[float], xs: list[float]) -> tuple[float, list[float]]:
    residuals = []
    basis_values = []
    for x in xs:
        target = math.pi**2 * math.sin(math.pi * x)
        row = [
            (k + 1) ** 2 * math.pi**2 * math.sin((k + 1) * math.pi * x)
            for k in range(len(weights))
        ]
        prediction = sum(weight * value for weight, value in zip(weights, row))
        residual = prediction - target
        residuals.append(residual)
        basis_values.append(row)

    n = len(xs)
    loss = sum(residual * residual for residual in residuals) / n
    gradients = []
    for index in range(len(weights)):
        gradient = 2 * sum(
            residual * row[index]
            for residual, row in zip(residuals, basis_values)
        ) / n
        gradients.append(gradient)
    return loss, gradients


def _relative_l2_error(weights: list[float], xs: list[float]) -> float:
    numerator = 0.0
    denominator = 0.0
    for x in xs:
        exact = math.sin(math.pi * x)
        prediction = sum(
            weight * math.sin((index + 1) * math.pi * x)
            for index, weight in enumerate(weights)
        )
        numerator += (prediction - exact) ** 2
        denominator += exact**2
    return math.sqrt(numerator / denominator)
