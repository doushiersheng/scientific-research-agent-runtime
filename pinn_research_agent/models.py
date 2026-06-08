from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    """Allowed lifecycle states for a task."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class Task:
    """A unit of work managed by the local runtime."""

    id: str
    title: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    blocked_by: list[str] = field(default_factory=list)
    attempts: int = 0
    max_attempts: int = 1
    result: Any | None = None
    error: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert this task to a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "blocked_by": self.blocked_by,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "result": self.result,
            "error": self.error,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        """Restore a task from a JSON-friendly dictionary."""
        return cls(
            id=data["id"],
            title=data["title"],
            description=data["description"],
            status=TaskStatus(data.get("status", TaskStatus.PENDING)),
            blocked_by=list(data.get("blocked_by", [])),
            attempts=int(data.get("attempts", 0)),
            max_attempts=int(data.get("max_attempts", 1)),
            result=data.get("result"),
            error=data.get("error"),
            tool_name=data.get("tool_name"),
            tool_args=dict(data.get("tool_args", {})),
        )
