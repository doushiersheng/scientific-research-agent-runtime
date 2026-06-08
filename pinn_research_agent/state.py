from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from json import JSONDecodeError
from pathlib import Path
from typing import Any

from pinn_research_agent.models import Task


@dataclass
class Session:
    """Long-term memory for one local runtime session."""

    session_id: str
    created_at: str
    last_active_at: str
    goals: list[str] = field(default_factory=list)
    triggered_skills: list[str] = field(default_factory=list)
    approved_tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "last_active_at": self.last_active_at,
            "goals": self.goals,
            "triggered_skills": self.triggered_skills,
            "approved_tools": self.approved_tools,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        return cls(
            session_id=data["session_id"],
            created_at=data["created_at"],
            last_active_at=data["last_active_at"],
            goals=list(data.get("goals", [])),
            triggered_skills=list(data.get("triggered_skills", [])),
            approved_tools=list(data.get("approved_tools", [])),
        )


class State:
    """Persistent runtime state stored as a JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.tasks: list[Task] = []
        self.history: list[dict[str, Any]] = []
        self.waiting_for_approval: list[str] = []
        self.approved_tasks: list[str] = []
        self.current_session: Session | None = None
        self.goals: dict[str, list[dict[str, Any]]] = {
            "active_goals": [],
            "completed_goals": [],
            "generated_goals": [],
        }

    def load(self) -> None:
        """Load tasks and history from disk if the state file exists."""
        if not self.path.exists():
            return

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except JSONDecodeError:
            return
        self.tasks = [Task.from_dict(item) for item in data.get("tasks", [])]
        self.history = list(data.get("history", []))
        self.waiting_for_approval = list(data.get("waiting_for_approval", []))
        self.approved_tasks = list(data.get("approved_tasks", []))
        session_data = data.get("current_session")
        if session_data is not None:
            self.current_session = Session.from_dict(session_data)
        goals_data = data.get("goals", {})
        self.goals = {
            "active_goals": list(goals_data.get("active_goals", [])),
            "completed_goals": list(goals_data.get("completed_goals", [])),
            "generated_goals": list(goals_data.get("generated_goals", [])),
        }

    def save(self) -> None:
        """Write tasks and history to disk."""
        self.touch_session()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "tasks": [task.to_dict() for task in self.tasks],
            "history": self.history,
            "waiting_for_approval": self.waiting_for_approval,
            "approved_tasks": self.approved_tasks,
            "current_session": (
                self.current_session.to_dict() if self.current_session else None
            ),
            "goals": self.goals,
        }
        self.path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def ensure_session(self) -> Session:
        """Create a session if this state does not have one yet."""
        if self.current_session is None:
            now = self._now()
            self.current_session = Session(
                session_id=f"session-{now}",
                created_at=now,
                last_active_at=now,
            )
        return self.current_session

    def touch_session(self) -> None:
        """Update session activity time."""
        session = self.ensure_session()
        session.last_active_at = self._now()

    def record_goal(self, goal: str) -> None:
        session = self.ensure_session()
        session.goals.append(goal)
        self.touch_session()

    def record_triggered_skill(self, skill_name: str) -> None:
        session = self.ensure_session()
        session.triggered_skills.append(skill_name)
        self.touch_session()

    def record_approved_tool(self, tool_name: str) -> None:
        session = self.ensure_session()
        session.approved_tools.append(tool_name)
        self.touch_session()

    def memory_summary(self) -> dict[str, Any]:
        """Return a small summary of long-term session memory."""
        session = self.ensure_session()
        skill_counts = Counter(session.triggered_skills)
        most_common = skill_counts.most_common(1)
        return {
            "most_common_skill": most_common[0][0] if most_common else None,
            "recent_goals": session.goals[-5:],
            "recent_approved_tools": session.approved_tools[-5:],
            "recent_analyzer_findings": self._recent_analyzer_findings(),
            "active_goals": [item["goal"] for item in self.goals["active_goals"]],
            "completed_goals": [
                item["goal"] for item in self.goals["completed_goals"][-5:]
            ],
            "generated_goals": [
                item["goal"] for item in self.goals["generated_goals"][-5:]
            ],
        }

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _recent_analyzer_findings(self) -> list[str]:
        findings: list[str] = []
        for event in self.history:
            if event.get("event") != "analyzer_finding":
                continue
            detail = event.get("detail", {})
            finding = detail.get("finding")
            if finding is not None:
                findings.append(finding)
        return findings[-5:]
