from __future__ import annotations

from pinn_research_agent.models import Task, TaskStatus


class Scheduler:
    """Selects the next pending task whose dependencies are complete."""

    def select_next(self, tasks: list[Task]) -> Task | None:
        completed_ids = {
            task.id
            for task in tasks
            if task.status in {TaskStatus.DONE, TaskStatus.FAILED}
        }

        for task in tasks:
            if task.status != TaskStatus.PENDING:
                continue
            if self.dependencies_done(task, completed_ids):
                return task

        return None

    def dependencies_done(self, task: Task, completed_ids: set[str]) -> bool:
        """Return True when all dependencies in blocked_by have completed."""
        return all(dependency_id in completed_ids for dependency_id in task.blocked_by)
