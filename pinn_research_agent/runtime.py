from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pinn_research_agent.agents import AgentEventBus, build_default_event_bus
from pinn_research_agent.goals import GoalManager
from pinn_research_agent.models import Task, TaskStatus
from pinn_research_agent.scheduler import Scheduler
from pinn_research_agent.state import State
from pinn_research_agent.tools import ToolCallRecord, ToolRegistry


class RuntimeLoop:
    """Runs schedulable tasks, invokes tools, and persists state changes."""

    def __init__(
        self,
        state: State,
        scheduler: Scheduler,
        tools: ToolRegistry,
        event_bus: AgentEventBus | None = None,
        goal_manager: GoalManager | None = None,
    ) -> None:
        self.state = state
        self.scheduler = scheduler
        self.tools = tools
        self.event_bus = event_bus or build_default_event_bus()
        self.goal_manager = goal_manager or GoalManager(self.state, self.event_bus)

    def run_until_idle(self) -> None:
        """Run tasks until no pending task is currently eligible."""
        self.state.touch_session()
        while True:
            task = self.scheduler.select_next(self.state.tasks)
            if task is None:
                self.state.save()
                return

            self.run_task(task)
            self.goal_manager.mark_completed_goals()
            self.state.touch_session()
            self.state.save()

    def run_task(self, task: Task) -> None:
        """Execute a single task and update its lifecycle fields."""
        if self._needs_approval(task):
            self._block_for_approval(task)
            return

        task.status = TaskStatus.RUNNING
        task.attempts += 1
        task.error = None
        self._record_history(task, "started")

        try:
            if task.tool_name is None:
                raise ValueError(f"Task {task.id} does not define a tool_name.")

            self._record_tool_call_started(task)
            task.result = self.tools.call(task.tool_name, **task.tool_args)
            self._record_latest_tool_call(task)
            task.status = TaskStatus.DONE
            self._record_history(task, "done", result=task.result)
        except Exception as exc:
            if task.tool_name is not None:
                self._record_latest_tool_call(task)
            task.error = str(exc)
            task.status = self._failure_status(task)
            self._record_history(task, task.status.value, error=task.error)
            if task.status == TaskStatus.FAILED:
                self._add_skill_tasks(task)

        if task.status in {TaskStatus.DONE, TaskStatus.FAILED}:
            self._record_analyzer_findings(task)

    def approve_task(self, task_id: str) -> None:
        """Mark a blocked task as approved so it can run later."""
        task = self._find_task(task_id)
        if task.status != TaskStatus.BLOCKED:
            raise ValueError(f"Task is not waiting for approval: {task_id}")

        task.status = TaskStatus.PENDING
        if task_id in self.state.waiting_for_approval:
            self.state.waiting_for_approval.remove(task_id)
        if task_id not in self.state.approved_tasks:
            self.state.approved_tasks.append(task_id)
        if task.tool_name is not None:
            self.state.record_approved_tool(task.tool_name)

        self.state.history.append(
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "event": "approval_granted",
                "task_id": task.id,
                "tool_name": task.tool_name,
                "detail": {
                    "message": "Human approval granted.",
                },
            }
        )
        self.state.save()

    def _failure_status(self, task: Task) -> TaskStatus:
        if task.attempts >= task.max_attempts:
            return TaskStatus.FAILED
        return TaskStatus.PENDING

    def _needs_approval(self, task: Task) -> bool:
        if task.tool_name is None:
            return False
        if task.id in self.state.approved_tasks:
            return False
        return self.tools.requires_approval(task.tool_name)

    def _block_for_approval(self, task: Task) -> None:
        task.status = TaskStatus.BLOCKED
        if task.id not in self.state.waiting_for_approval:
            self.state.waiting_for_approval.append(task.id)

        self.state.history.append(
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "event": "approval_required",
                "task_id": task.id,
                "tool_name": task.tool_name,
                "detail": {
                    "message": "Tool requires human approval before execution.",
                    "tool_args": task.tool_args,
                },
            }
        )

    def _find_task(self, task_id: str) -> Task:
        for task in self.state.tasks:
            if task.id == task_id:
                return task
        raise KeyError(f"Unknown task: {task_id}")

    def _add_skill_tasks(self, task: Task) -> None:
        latest_event = self.state.history[-1]
        responses = self.event_bus.publish(
            {
                "type": "FAILED",
                "task": task,
                "state": self.state,
                "latest_event": latest_event,
            }
        )
        new_tasks: list[Task] = []
        generated_goals: list[str] = []
        for response in responses:
            new_tasks.extend(response["response"].get("new_tasks", []))
            generated_goals.extend(response["response"].get("generated_goals", []))

        for goal in generated_goals:
            self.goal_manager.generate_goal(goal, source_event=latest_event)

        if new_tasks:
            self.state.tasks.extend(new_tasks)
            self.state.history.append(
                {
                    "time": datetime.now(timezone.utc).isoformat(),
                    "event": "skill_tasks_added",
                    "task_id": task.id,
                    "tool_name": None,
                    "detail": {
                        "new_task_ids": [new_task.id for new_task in new_tasks],
                    },
                }
            )

    def _record_analyzer_findings(self, task: Task) -> None:
        existing_findings = {
            event.get("detail", {}).get("finding")
            for event in self.state.history
            if event.get("event") == "analyzer_finding"
        }
        responses = self.event_bus.publish(
            {
                "type": "task_completed",
                "task": task,
                "state": self.state,
                "history": self.state.history,
            }
        )
        findings: list[str] = []
        for response in responses:
            findings.extend(response["response"].get("findings", []))

        for finding in findings:
            if finding in existing_findings:
                continue
            event = (
                {
                    "time": datetime.now(timezone.utc).isoformat(),
                    "event": "analyzer_finding",
                    "task_id": task.id,
                    "tool_name": task.tool_name,
                    "detail": {
                        "finding": finding,
                    },
                }
            )
            self.state.history.append(event)
            responses = self.event_bus.publish({"type": "analyzer_finding", "event": event})
            for response in responses:
                for goal in response["response"].get("generated_goals", []):
                    self.goal_manager.generate_goal(goal, source_event=event)

    def _record_tool_call_started(self, task: Task) -> None:
        self.state.history.append(
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "event": "tool_call_started",
                "task_id": task.id,
                "tool_name": task.tool_name,
                "detail": {
                    "args": task.tool_args,
                },
            }
        )

    def _record_latest_tool_call(self, task: Task) -> None:
        if not self.tools.records:
            return

        record = self.tools.records[-1]
        self._record_tool_call(task=task, record=record)

    def _record_tool_call(self, task: Task, record: ToolCallRecord) -> None:
        event = "tool_call_succeeded" if record.success else "tool_call_failed"
        self.state.history.append(
            {
                "time": record.time,
                "event": event,
                "task_id": task.id,
                "tool_name": record.tool_name,
                "detail": {
                    "args": record.args,
                    "success": record.success,
                    "result_preview": record.result_preview,
                    "error": record.error,
                },
            }
        )

    def _record_history(
        self,
        task: Task,
        event: str,
        result: Any | None = None,
        error: str | None = None,
    ) -> None:
        self.state.history.append(
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "task_id": task.id,
                "tool_name": task.tool_name,
                "detail": {
                    "result": result,
                    "error": error,
                },
            }
        )
