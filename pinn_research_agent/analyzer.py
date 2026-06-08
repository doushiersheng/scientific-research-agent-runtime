from __future__ import annotations

from typing import Any

from pinn_research_agent.state import State


class Analyzer:
    """Infers simple runtime findings from task and event history."""

    def analyze(
        self,
        state: State,
        history: list[dict[str, Any]],
    ) -> list[str]:
        findings: list[str] = []

        if self._has_three_recent_failures(history):
            findings.append("Runtime appears unstable.")

        if self._has_recurring_cuda_oom(state):
            findings.append("GPU memory pressure is recurring.")

        return findings

    def _has_three_recent_failures(self, history: list[dict[str, Any]]) -> bool:
        task_events = [
            event
            for event in history
            if event.get("event") in {"done", "failed"}
        ]
        if len(task_events) < 3:
            return False
        return all(event.get("event") == "failed" for event in task_events[-3:])

    def _has_recurring_cuda_oom(self, state: State) -> bool:
        session = state.ensure_session()
        return len(session.triggered_skills) >= 2 and all(
            skill_name == "cuda_oom"
            for skill_name in session.triggered_skills[-2:]
        )
