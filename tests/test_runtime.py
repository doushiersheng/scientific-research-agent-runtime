from pathlib import Path

from pinn_research_agent.agents import build_default_event_bus
from pinn_research_agent.goals import GoalManager
from pinn_research_agent.models import Task, TaskStatus
from pinn_research_agent.runtime import RuntimeLoop
from pinn_research_agent.scheduler import Scheduler
from pinn_research_agent.state import State
from pinn_research_agent.tools import (
    ToolRegistry,
    delete_report,
    diagnose_loss_failure,
    generate_diagnostic_loss_log,
    list_files,
    parse_loss_log,
    reduce_batch_size,
    retry_training,
    run_poisson_pinn,
    simulate_cuda_oom,
    write_experiment_report,
    write_failure_diagnosis_report,
    write_report,
)


def build_registry(workspace: Path) -> ToolRegistry:
    registry = ToolRegistry(workspace)
    registry.register("list_files", list_files)
    registry.register("write_report", write_report)
    registry.register("run_poisson_pinn", run_poisson_pinn)
    registry.register("parse_loss_log", parse_loss_log)
    registry.register("write_experiment_report", write_experiment_report)
    registry.register("generate_diagnostic_loss_log", generate_diagnostic_loss_log)
    registry.register("diagnose_loss_failure", diagnose_loss_failure)
    registry.register("write_failure_diagnosis_report", write_failure_diagnosis_report)
    registry.register("delete_report", delete_report, requires_approval=True)
    registry.register("simulate_cuda_oom", simulate_cuda_oom)
    registry.register("reduce_batch_size", reduce_batch_size)
    registry.register("retry_training", retry_training)
    return registry


def build_runtime(tmp_path: Path, tasks: list[Task]) -> tuple[RuntimeLoop, State]:
    state = State(tmp_path / "state.json")
    state.tasks = tasks
    state.ensure_session()
    event_bus = build_default_event_bus()
    runtime = RuntimeLoop(
        state=state,
        scheduler=Scheduler(),
        tools=build_registry(tmp_path),
        event_bus=event_bus,
        goal_manager=GoalManager(state, event_bus),
    )
    return runtime, state


def test_scheduler_respects_dependencies() -> None:
    first = Task(id="task-1", title="First", description="First")
    second = Task(
        id="task-2",
        title="Second",
        description="Second",
        blocked_by=["task-1"],
    )
    scheduler = Scheduler()

    assert scheduler.select_next([first, second]) == first
    first.status = TaskStatus.DONE
    assert scheduler.select_next([first, second]) == second


def test_runtime_blocks_dangerous_tool_until_approval(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "demo.md").write_text("demo", encoding="utf-8")
    task = Task(
        id="delete-report",
        title="Delete report",
        description="Delete report after approval.",
        tool_name="delete_report",
        tool_args={"path": "reports/demo.md"},
    )
    runtime, state = build_runtime(tmp_path, [task])

    runtime.run_until_idle()

    assert task.status == TaskStatus.BLOCKED
    assert state.waiting_for_approval == ["delete-report"]
    assert (tmp_path / "reports" / "demo.md").exists()

    runtime.approve_task("delete-report")
    runtime.run_until_idle()

    assert task.status == TaskStatus.DONE
    assert not (tmp_path / "reports" / "demo.md").exists()


def test_cuda_oom_failure_creates_recovery_tasks(tmp_path: Path) -> None:
    task = Task(
        id="oom",
        title="Simulate CUDA OOM",
        description="Trigger recovery skill.",
        max_attempts=1,
        tool_name="simulate_cuda_oom",
    )
    runtime, state = build_runtime(tmp_path, [task])

    runtime.run_until_idle()

    task_ids = {item.id for item in state.tasks}
    assert task.status == TaskStatus.FAILED
    assert "oom-reduce-batch-size" in task_ids
    assert "oom-retry-training" in task_ids
    assert state.ensure_session().triggered_skills == ["cuda_oom"]


def test_poisson_pinn_workflow_generates_metrics_and_report(tmp_path: Path) -> None:
    tasks = [
        Task(
            id="run",
            title="Run Poisson PINN",
            description="Run experiment.",
            tool_name="run_poisson_pinn",
            tool_args={
                "output_dir": "experiment_runs/poisson_pinn",
                "epochs": 20,
                "learning_rate": 0.01,
                "collocation_points": 16,
            },
        ),
        Task(
            id="parse",
            title="Parse loss",
            description="Parse loss log.",
            blocked_by=["run"],
            tool_name="parse_loss_log",
            tool_args={"path": "experiment_runs/poisson_pinn/poisson_pinn_loss.jsonl"},
        ),
        Task(
            id="report",
            title="Write report",
            description="Write report.",
            blocked_by=["parse"],
            tool_name="write_experiment_report",
            tool_args={
                "metrics_path": "experiment_runs/poisson_pinn/poisson_pinn_metrics.json",
                "parsed_metrics_path": "experiment_runs/poisson_pinn/parsed_loss_metrics.json",
                "report_path": "reports/poisson_pinn_report.md",
            },
        ),
    ]
    runtime, state = build_runtime(tmp_path, tasks)

    runtime.run_until_idle()

    assert all(task.status == TaskStatus.DONE for task in state.tasks)
    assert (tmp_path / "experiment_runs" / "poisson_pinn" / "poisson_pinn_loss.jsonl").exists()
    assert (tmp_path / "experiment_runs" / "poisson_pinn" / "poisson_pinn_metrics.json").exists()
    report = tmp_path / "reports" / "poisson_pinn_report.md"
    assert report.exists()
    assert "Poisson PINN Experiment Report" in report.read_text(encoding="utf-8")


def test_loss_diagnosis_workflow_detects_plateau(tmp_path: Path) -> None:
    tasks = [
        Task(
            id="generate",
            title="Generate plateau log",
            description="Generate loss log.",
            tool_name="generate_diagnostic_loss_log",
            tool_args={
                "scenario": "plateau",
                "path": "experiment_runs/diagnostics/plateau_loss.jsonl",
                "epochs": 40,
            },
        ),
        Task(
            id="parse",
            title="Parse loss",
            description="Parse loss log.",
            blocked_by=["generate"],
            tool_name="parse_loss_log",
            tool_args={
                "path": "experiment_runs/diagnostics/plateau_loss.jsonl",
                "output_path": "experiment_runs/diagnostics/plateau_parsed_loss_metrics.json",
            },
        ),
        Task(
            id="diagnose",
            title="Diagnose loss",
            description="Create diagnosis.",
            blocked_by=["parse"],
            tool_name="diagnose_loss_failure",
            tool_args={
                "parsed_metrics_path": "experiment_runs/diagnostics/plateau_parsed_loss_metrics.json",
                "output_path": "experiment_runs/diagnostics/plateau_loss_diagnosis.json",
            },
        ),
        Task(
            id="report",
            title="Write report",
            description="Write diagnosis report.",
            blocked_by=["diagnose"],
            tool_name="write_failure_diagnosis_report",
            tool_args={
                "diagnosis_path": "experiment_runs/diagnostics/plateau_loss_diagnosis.json",
                "report_path": "reports/plateau_diagnosis_report.md",
            },
        ),
    ]
    runtime, state = build_runtime(tmp_path, tasks)

    runtime.run_until_idle()

    report = tmp_path / "reports" / "plateau_diagnosis_report.md"
    assert all(task.status == TaskStatus.DONE for task in state.tasks)
    assert report.exists()
    content = report.read_text(encoding="utf-8")
    assert "`plateau`" in content
    assert "Recommended Next Actions" in content
