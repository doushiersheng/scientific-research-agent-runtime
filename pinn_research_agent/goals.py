from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from pinn_research_agent.agents import AgentEventBus
from pinn_research_agent.models import Task, TaskStatus
from pinn_research_agent.state import State


class GoalManager:
    """Tracks user-driven and runtime-generated goals."""

    def __init__(self, state: State, event_bus: AgentEventBus) -> None:
        self.state = state
        self.event_bus = event_bus

    def set_initial_goal(self, goal: str, tasks: list[Task]) -> None:
        self.state.goals["active_goals"] = [
            {
                "goal": goal,
                "source": "user",
                "task_ids": [task.id for task in tasks],
            }
        ]

    def generate_goal(self, goal: str, source_event: dict[str, Any]) -> list[Task]:
        """Create tasks for a generated goal and add them to state."""
        if self._already_known(goal):
            return []

        tasks = self._plan_goal(goal)
        if not tasks:
            return []

        self._rename_tasks(goal=goal, tasks=tasks)
        self.state.tasks.extend(tasks)
        goal_record = {
            "goal": goal,
            "source": "runtime",
            "task_ids": [task.id for task in tasks],
        }
        self.state.goals["generated_goals"].append(goal_record)
        self.state.goals["active_goals"].append(goal_record)
        self.state.record_goal(goal)
        self.state.history.append(
            {
                "time": self._now(),
                "event": "goal_generated",
                "task_id": source_event.get("task_id"),
                "tool_name": source_event.get("tool_name"),
                "detail": {
                    "goal": goal,
                    "task_ids": [task.id for task in tasks],
                    "source_event": source_event.get("event"),
                },
            }
        )
        return tasks

    def mark_completed_goals(self) -> None:
        """Move active goals to completed when all their tasks reach a terminal state."""
        remaining_goals: list[dict[str, Any]] = []
        completed_goal_names = {
            item["goal"] for item in self.state.goals["completed_goals"]
        }

        for goal_record in self.state.goals["active_goals"]:
            task_ids = set(goal_record.get("task_ids", []))
            tasks = [task for task in self.state.tasks if task.id in task_ids]
            if tasks and all(self._is_terminal(task) for task in tasks):
                if goal_record["goal"] not in completed_goal_names:
                    self.state.goals["completed_goals"].append(goal_record)
                    completed_goal_names.add(goal_record["goal"])
                    self.state.history.append(
                        {
                            "time": self._now(),
                            "event": "goal_completed",
                            "task_id": None,
                            "tool_name": None,
                            "detail": {
                                "goal": goal_record["goal"],
                                "task_ids": list(task_ids),
                            },
                        }
                    )
            else:
                remaining_goals.append(goal_record)

        self.state.goals["active_goals"] = remaining_goals

    def _plan_goal(self, goal: str) -> list[Task]:
        responses = self.event_bus.publish({"type": "goal_received", "goal": goal})
        tasks: list[Task] = []
        for response in responses:
            tasks.extend(response["response"].get("tasks", []))
        return tasks

    def _rename_tasks(self, goal: str, tasks: list[Task]) -> None:
        prefix = self._unique_prefix(goal)
        id_map = {task.id: f"{prefix}-{task.id}" for task in tasks}
        for task in tasks:
            task.id = id_map[task.id]
            task.blocked_by = [id_map.get(task_id, task_id) for task_id in task.blocked_by]

    def _already_known(self, goal: str) -> bool:
        all_goals = []
        for key in ("active_goals", "completed_goals", "generated_goals"):
            all_goals.extend(item["goal"] for item in self.state.goals[key])
        return goal in all_goals

    def _unique_prefix(self, goal: str) -> str:
        base = self._slug(goal)
        existing_ids = {task.id for task in self.state.tasks}
        prefix = base
        index = 2
        while any(task_id.startswith(f"{prefix}-") for task_id in existing_ids):
            prefix = f"{base}-{index}"
            index += 1
        return prefix

    def _slug(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")

    def _is_terminal(self, task: Task) -> bool:
        return task.status in {TaskStatus.DONE, TaskStatus.FAILED}

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()
