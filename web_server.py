from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from main import build_demo_state, build_tool_registry
from pinn_research_agent.agents import build_default_event_bus
from pinn_research_agent.goals import GoalManager
from pinn_research_agent.models import TaskStatus
from pinn_research_agent.runtime import RuntimeLoop
from pinn_research_agent.scheduler import Scheduler
from pinn_research_agent.state import State


PROJECT_ROOT = Path(__file__).resolve().parent
STATE_PATH = PROJECT_ROOT / "runtime_web_state.json"
WEB_ROOT = PROJECT_ROOT / "web"


def build_runtime(state: State) -> RuntimeLoop:
    event_bus = build_default_event_bus()
    return RuntimeLoop(
        state=state,
        scheduler=Scheduler(),
        tools=build_tool_registry(workspace_root=PROJECT_ROOT),
        event_bus=event_bus,
        goal_manager=GoalManager(state, event_bus),
    )


def run_goal(goal: str) -> dict[str, Any]:
    event_bus = build_default_event_bus()
    state = build_demo_state(
        state_path=STATE_PATH,
        goal=goal,
        event_bus=event_bus,
    )
    runtime = RuntimeLoop(
        state=state,
        scheduler=Scheduler(),
        tools=build_tool_registry(workspace_root=PROJECT_ROOT),
        event_bus=event_bus,
        goal_manager=GoalManager(state, event_bus),
    )
    runtime.run_until_idle()
    state.load()
    return state_payload(state)


def approve_task(task_id: str) -> dict[str, Any]:
    state = State(path=STATE_PATH)
    state.load()
    runtime = build_runtime(state)
    runtime.approve_task(task_id)
    runtime.run_until_idle()
    state.load()
    return state_payload(state)


def state_payload(state: State | None = None) -> dict[str, Any]:
    if state is None:
        state = State(path=STATE_PATH)
        state.load()

    reports = []
    reports_dir = PROJECT_ROOT / "reports"
    if reports_dir.exists():
        for path in sorted(reports_dir.glob("*.md")):
            reports.append(
                {
                    "name": path.name,
                    "path": str(path.relative_to(PROJECT_ROOT)),
                    "content": path.read_text(encoding="utf-8"),
                }
            )

    status_counts: dict[str, int] = {status.value: 0 for status in TaskStatus}
    for task in state.tasks:
        status_counts[task.status.value] = status_counts.get(task.status.value, 0) + 1

    return {
        "tasks": [task.to_dict() for task in state.tasks],
        "history": state.history,
        "waiting_for_approval": state.waiting_for_approval,
        "approved_tasks": state.approved_tasks,
        "goals": state.goals,
        "memory": state.memory_summary(),
        "reports": reports,
        "status_counts": status_counts,
        "state_file": str(STATE_PATH),
    }


class PortfolioDemoHandler(BaseHTTPRequestHandler):
    server_version = "PINNPortfolioDemo/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._send_json(state_payload())
            return

        if parsed.path == "/" or parsed.path == "/index.html":
            self._send_file(WEB_ROOT / "index.html")
            return

        requested = unquote(parsed.path.lstrip("/"))
        candidate = (WEB_ROOT / requested).resolve()
        try:
            candidate.relative_to(WEB_ROOT.resolve())
        except ValueError:
            self._send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        if candidate.is_file():
            self._send_file(candidate)
            return

        self._send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        payload = self._read_json()

        try:
            if parsed.path == "/api/run":
                goal = str(payload.get("goal", "readme")).strip() or "readme"
                self._send_json(run_goal(goal))
                return

            if parsed.path == "/api/approve":
                task_id = str(payload.get("task_id", "")).strip()
                if not task_id:
                    self._send_error(HTTPStatus.BAD_REQUEST, "task_id is required")
                    return
                self._send_json(approve_task(task_id))
                return
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
            return

        self._send_error(HTTPStatus.NOT_FOUND, "Not found")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def _send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".png": "image/png",
        }.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the portfolio web demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), PortfolioDemoHandler)
    print(f"PINN Research Agent web demo: http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
