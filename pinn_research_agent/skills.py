from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pinn_research_agent.models import Task
from pinn_research_agent.state import State


@dataclass
class SkillAction:
    """One task template loaded from a skill file."""

    tool_name: str
    title: str
    description: str
    tool_args: dict[str, Any]


@dataclass
class Skill:
    """A file-defined rule that can create follow-up tasks."""

    name: str
    match: str
    actions: list[SkillAction]


class SkillEngine:
    """Loads JSON skills and creates follow-up tasks from failures."""

    def __init__(self, skills_dir: str | Path | None = None) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self.skills_dir = Path(skills_dir) if skills_dir else project_root / "skills"
        self.skills = self._load_skills()

    def evaluate(
        self,
        task: Task,
        state: State,
        latest_event: dict[str, Any],
    ) -> list[Task]:
        text = self._event_text(latest_event)

        for skill in self.skills:
            if skill.match.lower() in text:
                state.record_triggered_skill(skill.name)
                return self._tasks_from_skill(skill=skill, failed_task=task, state=state)

        return []

    def _load_skills(self) -> list[Skill]:
        if not self.skills_dir.exists():
            return []

        skills: list[Skill] = []
        for path in sorted(self.skills_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            actions = [
                SkillAction(
                    tool_name=item["tool_name"],
                    title=item["title"],
                    description=item["description"],
                    tool_args=dict(item.get("tool_args", {})),
                )
                for item in data.get("actions", [])
            ]
            skills.append(
                Skill(
                    name=data["name"],
                    match=data["match"],
                    actions=actions,
                )
            )
        return skills

    def _tasks_from_skill(
        self,
        skill: Skill,
        failed_task: Task,
        state: State,
    ) -> list[Task]:
        tasks: list[Task] = []

        for index, action in enumerate(skill.actions, start=1):
            base_id = f"{failed_task.id}-{self._slug(action.tool_name)}"
            new_task = Task(
                id=self._unique_id(state=state, new_tasks=tasks, base_id=base_id),
                title=action.title,
                description=action.description,
                blocked_by=[failed_task.id],
                tool_name=action.tool_name,
                tool_args=action.tool_args,
            )
            if index > 1:
                new_task.blocked_by.append(tasks[-1].id)
            tasks.append(new_task)

        return tasks

    def _event_text(self, event: dict[str, Any]) -> str:
        return str(event).lower()

    def _slug(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")

    def _unique_id(self, state: State, new_tasks: list[Task], base_id: str) -> str:
        existing_ids = {task.id for task in state.tasks}
        existing_ids.update(task.id for task in new_tasks)
        if base_id not in existing_ids:
            return base_id

        index = 2
        while f"{base_id}-{index}" in existing_ids:
            index += 1
        return f"{base_id}-{index}"
