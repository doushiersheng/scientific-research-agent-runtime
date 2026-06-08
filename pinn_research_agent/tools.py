from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pinn_research_agent.experiments import run_poisson_pinn_experiment


ToolFunc = Callable[..., Any]


@dataclass
class ToolCallRecord:
    """An audit record for one tool invocation."""

    time: str
    tool_name: str
    args: dict[str, Any]
    success: bool
    result_preview: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": self.time,
            "tool_name": self.tool_name,
            "args": self.args,
            "success": self.success,
            "result_preview": self.result_preview,
            "error": self.error,
        }


class ToolRegistry:
    """Stores tools, enforces workspace boundaries, and records calls."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._tools: dict[str, ToolFunc] = {}
        self._requires_approval: dict[str, bool] = {}
        self.records: list[ToolCallRecord] = []

    def register(
        self,
        name: str,
        func: ToolFunc,
        requires_approval: bool = False,
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = func
        self._requires_approval[name] = requires_approval

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            error = f"Unknown tool: {name}"
            self._record_call(
                tool_name=name,
                args=kwargs,
                success=False,
                error=error,
            )
            raise KeyError(error)

        try:
            result = self._tools[name](registry=self, **kwargs)
            self._record_call(
                tool_name=name,
                args=kwargs,
                success=True,
                result_preview=self._preview(result),
            )
            return result
        except Exception as exc:
            self._record_call(
                tool_name=name,
                args=kwargs,
                success=False,
                error=str(exc),
            )
            raise

    def requires_approval(self, name: str) -> bool:
        """Return True when a tool must wait for human approval."""
        return self._requires_approval.get(name, False)

    def safe_path(self, path: str | Path) -> Path:
        """Resolve a path and ensure it stays inside workspace_root."""
        raw_path = Path(path)
        if raw_path.is_absolute():
            candidate = raw_path.resolve()
        else:
            candidate = (self.workspace_root / raw_path).resolve()

        try:
            candidate.relative_to(self.workspace_root)
        except ValueError as exc:
            raise PermissionError(
                f"Path is outside workspace_root: {candidate}"
            ) from exc

        return candidate

    def records_as_dicts(self) -> list[dict[str, Any]]:
        """Return JSON-friendly audit records."""
        return [record.to_dict() for record in self.records]

    def _record_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        success: bool,
        result_preview: str | None = None,
        error: str | None = None,
    ) -> None:
        self.records.append(
            ToolCallRecord(
                time=datetime.now(timezone.utc).isoformat(),
                tool_name=tool_name,
                args=args,
                success=success,
                result_preview=result_preview,
                error=error,
            )
        )

    def _preview(self, result: Any, max_length: int = 200) -> str:
        text = repr(result)
        if len(text) <= max_length:
            return text
        return f"{text[:max_length]}..."


def read_file(registry: ToolRegistry, path: str) -> str:
    """Read a UTF-8 text file."""
    safe_file = registry.safe_path(path)
    return safe_file.read_text(encoding="utf-8")


def list_files(registry: ToolRegistry, path: str) -> list[str]:
    """List direct children under a directory."""
    safe_dir = registry.safe_path(path)
    return sorted(item.name for item in safe_dir.iterdir())


def write_report(registry: ToolRegistry, path: str, content: str) -> str:
    """Write a UTF-8 report file and return its path."""
    report_path = registry.safe_path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")
    return str(report_path)


def parse_log(registry: ToolRegistry, path: str) -> str:
    """Mock parser for experiment logs."""
    safe_log = registry.safe_path(path)
    if not safe_log.exists():
        return f"Mock parse completed. Log file not found yet: {safe_log.name}"
    return f"Mock parse completed for {safe_log.name}: loss appears stable."


def run_poisson_pinn(
    registry: ToolRegistry,
    output_dir: str = "experiment_runs/poisson_pinn",
    epochs: int = 80,
    learning_rate: float = 0.01,
    collocation_points: int = 32,
) -> dict[str, Any]:
    """Run a lightweight deterministic Poisson PINN-style experiment."""
    safe_output_dir = registry.safe_path(output_dir)
    result = run_poisson_pinn_experiment(
        output_dir=safe_output_dir,
        epochs=epochs,
        learning_rate=learning_rate,
        collocation_points=collocation_points,
    )
    return {
        "log_path": _relative_to_workspace(registry, Path(result["log_path"])),
        "metrics_path": _relative_to_workspace(registry, Path(result["metrics_path"])),
        "metrics": result["metrics"],
    }


def parse_loss_log(
    registry: ToolRegistry,
    path: str,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Parse a JSONL loss log and return convergence diagnostics."""
    safe_log = registry.safe_path(path)
    if not safe_log.exists():
        raise FileNotFoundError(f"Loss log not found: {path}")

    rows = [
        json.loads(line)
        for line in safe_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Loss log is empty: {path}")

    losses = [float(row["loss"]) for row in rows]
    initial_loss = losses[0]
    final_loss = losses[-1]
    finite_losses = [loss for loss in losses if math.isfinite(loss)]
    best_loss = min(finite_losses) if finite_losses else float("nan")
    best_epoch = losses.index(best_loss)
    status = _diagnose_loss_status(losses)
    if not math.isfinite(final_loss):
        loss_reduction = float("nan")
    else:
        loss_reduction = initial_loss - final_loss

    recent_window = losses[-min(10, len(losses)) :]
    finite_recent = [loss for loss in recent_window if math.isfinite(loss)]
    if len(finite_recent) >= 2:
        recent_delta = finite_recent[0] - finite_recent[-1]
    else:
        recent_delta = float("nan")

    if any(not math.isfinite(loss) for loss in losses):
        status = "nan_detected"

    metrics = {
        "epochs": int(rows[-1]["epoch"]),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "loss_reduction": loss_reduction,
        "recent_delta": recent_delta,
        "status": status,
    }
    metrics_path = (
        registry.safe_path(output_path)
        if output_path
        else safe_log.with_name("parsed_loss_metrics.json")
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "metrics_path": _relative_to_workspace(registry, metrics_path),
        "metrics": metrics,
    }


def generate_diagnostic_loss_log(
    registry: ToolRegistry,
    scenario: str = "plateau",
    path: str = "experiment_runs/diagnostics/loss.jsonl",
    epochs: int = 40,
) -> str:
    """Generate deterministic loss logs for failure diagnosis demos."""
    safe_log = registry.safe_path(path)
    safe_log.parent.mkdir(parents=True, exist_ok=True)
    losses = _diagnostic_losses(scenario=scenario, epochs=epochs)
    with safe_log.open("w", encoding="utf-8") as log_file:
        for epoch, loss in enumerate(losses):
            log_file.write(json.dumps({"epoch": epoch, "loss": loss}) + "\n")
    return _relative_to_workspace(registry, safe_log)


def diagnose_loss_failure(
    registry: ToolRegistry,
    parsed_metrics_path: str = "experiment_runs/diagnostics/parsed_loss_metrics.json",
    output_path: str = "experiment_runs/diagnostics/loss_diagnosis.json",
) -> dict[str, Any]:
    """Convert parsed loss metrics into root-cause hypotheses and next actions."""
    safe_metrics = registry.safe_path(parsed_metrics_path)
    safe_output = registry.safe_path(output_path)
    metrics = json.loads(safe_metrics.read_text(encoding="utf-8"))
    status = metrics.get("status")
    diagnosis = _diagnosis_for_status(status)
    payload = {
        "status": status,
        "root_cause": diagnosis["root_cause"],
        "recommendations": diagnosis["recommendations"],
        "metrics": metrics,
    }
    safe_output.parent.mkdir(parents=True, exist_ok=True)
    safe_output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "diagnosis_path": _relative_to_workspace(registry, safe_output),
        "diagnosis": payload,
    }


def write_failure_diagnosis_report(
    registry: ToolRegistry,
    diagnosis_path: str = "experiment_runs/diagnostics/loss_diagnosis.json",
    report_path: str = "reports/loss_diagnosis_report.md",
) -> str:
    """Write a markdown report for an experiment failure diagnosis."""
    safe_diagnosis = registry.safe_path(diagnosis_path)
    safe_report = registry.safe_path(report_path)
    diagnosis = json.loads(safe_diagnosis.read_text(encoding="utf-8"))
    metrics = diagnosis["metrics"]
    recommendations = "\n".join(
        f"- {item}" for item in diagnosis["recommendations"]
    )
    safe_report.parent.mkdir(parents=True, exist_ok=True)
    safe_report.write_text(
        (
            "# Experiment Failure Diagnosis Report\n\n"
            "## Detected Status\n\n"
            f"`{diagnosis['status']}`\n\n"
            "## Root-Cause Hypothesis\n\n"
            f"{diagnosis['root_cause']}\n\n"
            "## Metrics\n\n"
            f"- Initial loss: {metrics['initial_loss']}\n"
            f"- Final loss: {metrics['final_loss']}\n"
            f"- Best loss: {metrics['best_loss']}\n"
            f"- Recent delta: {metrics['recent_delta']}\n\n"
            "## Recommended Next Actions\n\n"
            f"{recommendations}\n"
        ),
        encoding="utf-8",
    )
    return str(safe_report)


def write_experiment_report(
    registry: ToolRegistry,
    metrics_path: str = "experiment_runs/poisson_pinn/poisson_pinn_metrics.json",
    parsed_metrics_path: str = "experiment_runs/poisson_pinn/parsed_loss_metrics.json",
    report_path: str = "reports/poisson_pinn_report.md",
) -> str:
    """Write a markdown report from experiment and parsed loss metrics."""
    safe_metrics = registry.safe_path(metrics_path)
    safe_parsed = registry.safe_path(parsed_metrics_path)
    safe_report = registry.safe_path(report_path)
    metrics = json.loads(safe_metrics.read_text(encoding="utf-8"))
    parsed = json.loads(safe_parsed.read_text(encoding="utf-8"))
    safe_report.parent.mkdir(parents=True, exist_ok=True)
    safe_report.write_text(
        (
            "# Poisson PINN Experiment Report\n\n"
            "## Experiment\n\n"
            "- Problem: 1D Poisson equation with zero boundary conditions\n"
            "- Exact solution: `sin(pi*x)`\n"
            "- Model: sine-basis PINN-style approximation\n\n"
            "## Metrics\n\n"
            f"- Initial residual loss: {metrics['initial_loss']:.6f}\n"
            f"- Final residual loss: {metrics['final_loss']:.6f}\n"
            f"- Best epoch: {metrics['best_epoch']}\n"
            f"- Best loss: {metrics['best_loss']:.6f}\n"
            f"- Relative L2 error: {metrics['relative_l2_error']:.6f}\n"
            f"- Experiment status: {metrics['status']}\n"
            f"- Parsed loss status: {parsed['status']}\n\n"
            "## Agent Runtime Trace\n\n"
            "The runtime planned the experiment, executed the local experiment tool, "
            "parsed the generated JSONL loss log, and wrote this report as a final "
            "artifact.\n"
        ),
        encoding="utf-8",
    )
    return str(safe_report)


def reduce_batch_size(registry: ToolRegistry, current_batch_size: int = 32) -> str:
    """Mock tool that suggests a smaller batch size."""
    new_batch_size = max(1, current_batch_size // 2)
    return f"Reduced batch size from {current_batch_size} to {new_batch_size}."


def retry_training(registry: ToolRegistry) -> str:
    """Mock tool that represents retrying a training run."""
    return "Mock training retry completed."


def inspect_tensor_shape(registry: ToolRegistry, tensor_name: str = "unknown") -> str:
    """Mock tool that reports tensor shape information."""
    return f"Mock tensor inspection completed for {tensor_name}: shape=(32, 1)."


def simulate_cuda_oom(registry: ToolRegistry) -> str:
    """Mock failure tool that triggers the CUDA OOM skill."""
    raise RuntimeError("CUDA out of memory")


def simulate_shape_mismatch(registry: ToolRegistry) -> str:
    """Mock failure tool that triggers the shape mismatch skill."""
    raise RuntimeError("shape mismatch")


def delete_report(registry: ToolRegistry, path: str) -> str:
    """Dangerous tool that deletes a report file after approval."""
    report_path = registry.safe_path(path)
    if not report_path.exists():
        return f"Report does not exist: {report_path}"
    report_path.unlink()
    return f"Deleted report: {report_path}"


def overwrite_report(registry: ToolRegistry, path: str) -> str:
    """Dangerous tool that overwrites a report file after approval."""
    report_path = registry.safe_path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("Overwritten by approved dangerous tool.\n", encoding="utf-8")
    return f"Overwrote report: {report_path}"


def _relative_to_workspace(registry: ToolRegistry, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(registry.workspace_root))
    except ValueError:
        return str(path)


def _diagnose_loss_status(losses: list[float]) -> str:
    if any(not math.isfinite(loss) for loss in losses):
        return "nan_detected"
    if len(losses) < 3:
        return "insufficient_data"

    initial_loss = losses[0]
    final_loss = losses[-1]
    best_loss = min(losses)
    if final_loss <= initial_loss * 0.1:
        return "converged"
    if final_loss > initial_loss * 1.2 or final_loss > best_loss * 5:
        return "diverging"

    window = losses[-min(10, len(losses)) :]
    recent_delta = window[0] - window[-1]
    if abs(recent_delta) <= max(1e-8, abs(window[0]) * 0.01):
        return "plateau"
    if final_loss < initial_loss:
        return "decreasing"
    return "not_decreasing"


def _diagnostic_losses(scenario: str, epochs: int) -> list[float]:
    normalized = scenario.lower().strip()
    if normalized == "nan":
        return [
            1.0 / (epoch + 1) if epoch < epochs // 2 else float("nan")
            for epoch in range(epochs + 1)
        ]
    if normalized == "divergence":
        return [1.0 * (1.12**epoch) for epoch in range(epochs + 1)]
    if normalized == "plateau":
        return [
            1.0 / (epoch + 1) if epoch < epochs // 2 else 0.2
            for epoch in range(epochs + 1)
        ]
    return [1.0 / (epoch + 1) for epoch in range(epochs + 1)]


def _diagnosis_for_status(status: str) -> dict[str, Any]:
    if status == "nan_detected":
        return {
            "root_cause": "Loss became NaN, which often indicates numerical instability.",
            "recommendations": [
                "Lower the learning rate.",
                "Enable gradient clipping.",
                "Check PDE residual scaling and boundary loss weights.",
            ],
        }
    if status == "diverging":
        return {
            "root_cause": "Loss is increasing or moving away from its best value.",
            "recommendations": [
                "Reduce learning rate or switch optimizer schedule.",
                "Normalize inputs and residual terms.",
                "Inspect collocation sampling and loss weighting.",
            ],
        }
    if status == "plateau":
        return {
            "root_cause": "Loss improvement has stalled over the recent window.",
            "recommendations": [
                "Increase collocation points around high-residual regions.",
                "Adjust boundary/residual loss weights.",
                "Try a second optimizer phase or longer training.",
            ],
        }
    return {
        "root_cause": "No severe failure pattern was detected from the loss log.",
        "recommendations": [
            "Continue training or compare against validation metrics.",
            "Inspect residual plots before changing the configuration.",
        ],
    }
