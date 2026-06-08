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
    list_files,
    reduce_batch_size,
    retry_training,
    simulate_cuda_oom,
    write_report,
)


def build_registry(workspace: Path) -> ToolRegistry:
    registry = ToolRegistry(workspace)
    registry.register("list_files", list_files)
    registry.register("write_report", write_report)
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

