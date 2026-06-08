import argparse
import os
from pathlib import Path

from pinn_research_agent.agents import AgentEventBus, build_default_event_bus
from pinn_research_agent.goals import GoalManager
from pinn_research_agent.runtime import RuntimeLoop
from pinn_research_agent.scheduler import Scheduler
from pinn_research_agent.state import State
from pinn_research_agent.tools import (
    ToolRegistry,
    delete_report,
    diagnose_loss_failure,
    generate_diagnostic_loss_log,
    inspect_tensor_shape,
    list_files,
    parse_loss_log,
    overwrite_report,
    parse_log,
    read_file,
    reduce_batch_size,
    retry_training,
    run_poisson_pinn,
    simulate_cuda_oom,
    simulate_shape_mismatch,
    write_experiment_report,
    write_failure_diagnosis_report,
    write_report,
)


def build_demo_state(
    state_path: Path,
    goal: str,
    event_bus: AgentEventBus,
) -> State:
    """Create a clean demo state from a user goal."""
    state = State(path=state_path)
    state.load()
    state.ensure_session()
    state.record_goal(goal)
    responses = event_bus.publish({"type": "goal_received", "goal": goal})
    planned_tasks = []
    for response in responses:
        planned_tasks.extend(response["response"].get("tasks", []))
    state.tasks = planned_tasks
    state.history = []
    state.waiting_for_approval = []
    state.approved_tasks = []
    GoalManager(state, event_bus).set_initial_goal(goal, planned_tasks)
    state.save()
    return state


def build_tool_registry(workspace_root: Path) -> ToolRegistry:
    """Register the local tools available to the runtime."""
    registry = ToolRegistry(workspace_root=workspace_root)
    registry.register("read_file", read_file)
    registry.register("list_files", list_files)
    registry.register("parse_log", parse_log)
    registry.register("run_poisson_pinn", run_poisson_pinn)
    registry.register("parse_loss_log", parse_loss_log)
    registry.register("write_experiment_report", write_experiment_report)
    registry.register("generate_diagnostic_loss_log", generate_diagnostic_loss_log)
    registry.register("diagnose_loss_failure", diagnose_loss_failure)
    registry.register("write_failure_diagnosis_report", write_failure_diagnosis_report)
    registry.register("reduce_batch_size", reduce_batch_size)
    registry.register("retry_training", retry_training)
    registry.register("inspect_tensor_shape", inspect_tensor_shape)
    registry.register("simulate_cuda_oom", simulate_cuda_oom)
    registry.register("simulate_shape_mismatch", simulate_shape_mismatch)
    registry.register("delete_report", delete_report, requires_approval=True)
    registry.register("overwrite_report", overwrite_report, requires_approval=True)
    registry.register("write_report", write_report)
    return registry


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the demo runtime."""
    parser = argparse.ArgumentParser(description="Run the local Agent Runtime demo.")
    parser.add_argument(
        "--goal",
        default="readme",
        help=(
            "Demo goal: readme, cuda_oom, shape_mismatch, loss, "
            "delete_report, or custom text."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    os.chdir(project_root)
    state_path = project_root / "runtime_state.json"
    goal = args.goal
    event_bus = build_default_event_bus()

    state = build_demo_state(state_path, goal, event_bus)
    scheduler = Scheduler()
    tools = build_tool_registry(workspace_root=project_root)
    goal_manager = GoalManager(state, event_bus)
    runtime = RuntimeLoop(
        state=state,
        scheduler=scheduler,
        tools=tools,
        event_bus=event_bus,
        goal_manager=goal_manager,
    )

    runtime.run_until_idle()

    print("Runtime finished.")
    print(f"Goal: {goal}")
    print(f"State saved to: {state_path}")
    print(f"Reports directory: {project_root / 'reports'}")
    print(f"Memory summary: {state.memory_summary()}")


if __name__ == "__main__":
    main()
