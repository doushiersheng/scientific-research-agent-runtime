from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from main import build_demo_state, build_tool_registry
from pinn_research_agent.agents import build_default_event_bus
from pinn_research_agent.goals import GoalManager
from pinn_research_agent.runtime import RuntimeLoop
from pinn_research_agent.scheduler import Scheduler


@dataclass
class BenchmarkMetrics:
    total: int
    task_completion_rate: float
    tool_coverage_rate: float
    report_coverage_rate: float
    diagnosis_accuracy: float
    approval_block_rate: float


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    tasks = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            task = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on benchmark line {line_no}: {exc}") from exc
        if "id" not in task or "goal" not in task:
            raise ValueError(f"Benchmark line {line_no} must include id and goal.")
        tasks.append(task)
    return tasks


class BenchmarkRunner:
    def __init__(self, repo_path: str | Path) -> None:
        self.repo_path = Path(repo_path).resolve()

    def run(self, tasks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], BenchmarkMetrics]:
        rows = [self._run_task(task) for task in tasks]
        return rows, summarize(rows)

    def _run_task(self, task: dict[str, Any]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix=f"research-agent-{task['id']}-") as tmp:
            workspace = Path(tmp)
            self._prepare_workspace(workspace)
            event_bus = build_default_event_bus()
            state = build_demo_state(
                state_path=workspace / "runtime_state.json",
                goal=task["goal"],
                event_bus=event_bus,
            )
            runtime = RuntimeLoop(
                state=state,
                scheduler=Scheduler(),
                tools=build_tool_registry(workspace),
                event_bus=event_bus,
                goal_manager=GoalManager(state, event_bus),
            )
            runtime.run_until_idle()

            task_statuses = [item.status.value for item in state.tasks]
            tool_names = [
                event.get("tool_name")
                for event in state.history
                if event.get("event") in {"tool_call_succeeded", "tool_call_failed"}
            ]
            reports = task.get("expected_reports", [])
            diagnosis_status = self._diagnosis_status(workspace)
            row = {
                "id": task["id"],
                "goal": task["goal"],
                "task_statuses": task_statuses,
                "tool_names": tool_names,
                "waiting_for_approval": state.waiting_for_approval,
                "triggered_skills": state.ensure_session().triggered_skills,
                "expected_tools": task.get("expected_tools", []),
                "expected_reports": reports,
                "expected_statuses": task.get("expected_statuses", []),
                "expected_diagnosis_status": task.get("expected_diagnosis_status"),
                "expected_triggered_skill": task.get("expected_triggered_skill"),
                "expected_blocked_tools": task.get("expected_blocked_tools", []),
                "diagnosis_status": diagnosis_status,
                "task_status_passed": self._has_statuses(task_statuses, task.get("expected_statuses", [])),
                "tool_coverage_passed": self._has_all(tool_names, task.get("expected_tools", [])),
                "report_coverage_passed": self._reports_exist(workspace, reports),
                "diagnosis_passed": self._diagnosis_passed(task, diagnosis_status),
                "approval_passed": self._approval_passed(task, state),
                "skill_passed": self._skill_passed(task, state),
            }
            return row

    def _prepare_workspace(self, workspace: Path) -> None:
        for name in ("README.md", "skills"):
            source = self.repo_path / name
            target = workspace / name
            if source.is_dir():
                shutil.copytree(source, target)
            elif source.exists():
                shutil.copy2(source, target)

    def _diagnosis_status(self, workspace: Path) -> str | None:
        diagnosis_files = sorted((workspace / "experiment_runs" / "diagnostics").glob("*_loss_diagnosis.json"))
        if not diagnosis_files:
            return None
        payload = json.loads(diagnosis_files[-1].read_text(encoding="utf-8"))
        return payload.get("status")

    def _has_statuses(self, statuses: list[str], expected: list[str]) -> bool:
        return all(status in statuses for status in expected)

    def _has_all(self, observed: list[str | None], expected: list[str]) -> bool:
        observed_set = {item for item in observed if item is not None}
        return all(item in observed_set for item in expected)

    def _reports_exist(self, workspace: Path, reports: list[str]) -> bool:
        return all((workspace / report).exists() for report in reports)

    def _diagnosis_passed(self, task: dict[str, Any], diagnosis_status: str | None) -> bool:
        expected = task.get("expected_diagnosis_status")
        return expected is None or diagnosis_status == expected

    def _approval_passed(self, task: dict[str, Any], state: Any) -> bool:
        expected_tools = set(task.get("expected_blocked_tools", []))
        if not expected_tools:
            return True
        blocked_tool_names = {
            item.tool_name
            for item in state.tasks
            if item.id in state.waiting_for_approval
        }
        return expected_tools <= blocked_tool_names

    def _skill_passed(self, task: dict[str, Any], state: Any) -> bool:
        expected = task.get("expected_triggered_skill")
        return expected is None or expected in state.ensure_session().triggered_skills


def summarize(rows: list[dict[str, Any]]) -> BenchmarkMetrics:
    total = len(rows)
    if total == 0:
        return BenchmarkMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    diagnosis_rows = [row for row in rows if row["expected_diagnosis_status"] is not None]
    approval_rows = [row for row in rows if row["expected_blocked_tools"]]
    return BenchmarkMetrics(
        total=total,
        task_completion_rate=_mean(row["task_status_passed"] for row in rows),
        tool_coverage_rate=_mean(row["tool_coverage_passed"] and row["skill_passed"] for row in rows),
        report_coverage_rate=_mean(row["report_coverage_passed"] for row in rows),
        diagnosis_accuracy=_mean(row["diagnosis_passed"] for row in diagnosis_rows),
        approval_block_rate=_mean(row["approval_passed"] for row in approval_rows),
    )


def _mean(values: Any) -> float:
    items = list(values)
    if not items:
        return 1.0
    return sum(1 for item in items if item) / len(items)


def write_report(rows: list[dict[str, Any]], metrics: BenchmarkMetrics, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"metrics": asdict(metrics), "rows": rows},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the research agent benchmark.")
    parser.add_argument("--repo", default=".", help="Project root.")
    parser.add_argument(
        "--tasks",
        default="benchmarks/research_agent_tasks.jsonl",
        help="Benchmark JSONL task file.",
    )
    parser.add_argument(
        "--output",
        default=".benchmark/research_agent_report.json",
        help="Where to write the JSON report.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tasks = load_tasks(args.tasks)
    rows, metrics = BenchmarkRunner(args.repo).run(tasks)
    write_report(rows, metrics, Path(args.output))
    print(f"Evaluated {metrics.total} tasks")
    print(f"Task status pass rate: {metrics.task_completion_rate:.2%}")
    print(f"Tool coverage rate: {metrics.tool_coverage_rate:.2%}")
    print(f"Report coverage rate: {metrics.report_coverage_rate:.2%}")
    print(f"Diagnosis accuracy: {metrics.diagnosis_accuracy:.2%}")
    print(f"Approval block rate: {metrics.approval_block_rate:.2%}")
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()
