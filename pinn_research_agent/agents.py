from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from pinn_research_agent.analyzer import Analyzer
from pinn_research_agent.planner import Planner
from pinn_research_agent.skills import SkillEngine


class Agent(Protocol):
    """A small role agent that handles runtime events."""

    name: str
    role: str

    def handle(self, event: dict[str, Any]) -> dict[str, Any] | None:
        ...


class AgentEventBus:
    """Publishes events to subscribed role agents."""

    def __init__(self) -> None:
        self._agents: list[Agent] = []

    def subscribe(self, agent: Agent) -> None:
        self._agents.append(agent)

    def publish(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        responses: list[dict[str, Any]] = []
        for agent in self._agents:
            response = agent.handle(event)
            if response is not None:
                responses.append(
                    {
                        "agent": agent.name,
                        "role": agent.role,
                        "response": response,
                    }
                )
        return responses


@dataclass
class PlannerAgent:
    """Turns user goals into task graphs."""

    planner: Planner
    name: str = "planner-agent"
    role: str = "planning"

    def handle(self, event: dict[str, Any]) -> dict[str, Any] | None:
        if event.get("type") != "goal_received":
            return None

        goal = event["goal"]
        return {"tasks": self.planner.plan(goal)}


@dataclass
class RecoveryAgent:
    """Turns failure events into recovery tasks through SkillEngine."""

    skill_engine: SkillEngine
    name: str = "recovery-agent"
    role: str = "failure recovery"

    def handle(self, event: dict[str, Any]) -> dict[str, Any] | None:
        if event.get("type") not in {"FAILED", "task_failed"}:
            return None

        new_tasks = self.skill_engine.evaluate(
            task=event["task"],
            state=event["state"],
            latest_event=event["latest_event"],
        )
        generated_goals = []
        session = event["state"].ensure_session()
        if len(session.triggered_skills) >= 2 and all(
            skill_name == "cuda_oom"
            for skill_name in session.triggered_skills[-2:]
        ):
            generated_goals.append("optimize GPU memory usage")

        return {"new_tasks": new_tasks, "generated_goals": generated_goals}


@dataclass
class AnalyzerAgent:
    """Infers findings from runtime history."""

    analyzer: Analyzer
    name: str = "analyzer-agent"
    role: str = "runtime analysis"

    def handle(self, event: dict[str, Any]) -> dict[str, Any] | None:
        event_type = event.get("type")
        if event_type == "task_completed":
            findings = self.analyzer.analyze(
                state=event["state"],
                history=event["history"],
            )
            return {"findings": findings}

        if event_type == "analyzer_finding":
            finding = event["event"].get("detail", {}).get("finding")
            generated_goals = []
            if finding == "Runtime appears unstable.":
                generated_goals.append("stabilize runtime")
            return {"acknowledged": True, "generated_goals": generated_goals}

        return None


def build_default_event_bus() -> AgentEventBus:
    """Create the default local multi-agent runtime bus."""
    bus = AgentEventBus()
    bus.subscribe(PlannerAgent(planner=Planner()))
    bus.subscribe(RecoveryAgent(skill_engine=SkillEngine()))
    bus.subscribe(AnalyzerAgent(analyzer=Analyzer()))
    return bus
