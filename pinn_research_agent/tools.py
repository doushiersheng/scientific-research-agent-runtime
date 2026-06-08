from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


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
