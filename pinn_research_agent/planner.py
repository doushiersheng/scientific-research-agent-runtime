from __future__ import annotations

from pinn_research_agent.models import Task


class Planner:
    """A small rule-based planner that turns a user goal into tasks."""

    def plan(self, user_goal: str) -> list[Task]:
        goal = user_goal.lower()

        if "cuda_oom" in goal:
            return [
                Task(
                    id="task-1",
                    title="Simulate CUDA OOM",
                    description="Fail with a mock CUDA out of memory error.",
                    max_attempts=1,
                    tool_name="simulate_cuda_oom",
                    tool_args={},
                )
            ]

        if "shape_mismatch" in goal:
            return [
                Task(
                    id="task-1",
                    title="Simulate shape mismatch",
                    description="Fail with a mock shape mismatch error.",
                    max_attempts=1,
                    tool_name="simulate_shape_mismatch",
                    tool_args={},
                )
            ]

        if "delete_report" in goal:
            return [
                Task(
                    id="task-1",
                    title="Delete README report",
                    description="Delete the README report after human approval.",
                    tool_name="delete_report",
                    tool_args={"path": "reports/readme_report.md"},
                )
            ]

        if "stabilize runtime" in goal:
            return [
                Task(
                    id="task-1",
                    title="Write runtime stabilization plan",
                    description="Create a short plan after repeated runtime failures.",
                    tool_name="write_report",
                    tool_args={
                        "path": "reports/runtime_stabilization.md",
                        "content": (
                            "# Runtime Stabilization Plan\n\n"
                            "- Review recent failed tasks.\n"
                            "- Reduce risky automatic actions.\n"
                            "- Add focused diagnostics before retrying experiments.\n"
                        ),
                    },
                )
            ]

        if "optimize gpu memory usage" in goal:
            return [
                Task(
                    id="task-1",
                    title="Write GPU memory optimization plan",
                    description="Create a short plan after recurring CUDA OOM failures.",
                    tool_name="write_report",
                    tool_args={
                        "path": "reports/gpu_memory_optimization.md",
                        "content": (
                            "# GPU Memory Optimization Plan\n\n"
                            "- Reduce batch size.\n"
                            "- Enable gradient accumulation if needed.\n"
                            "- Inspect model and tensor memory usage.\n"
                        ),
                    },
                )
            ]

        if "diagnose" in goal and any(
            scenario in goal for scenario in ("nan", "plateau", "divergence")
        ):
            scenario = self._diagnostic_scenario(goal)
            return self._with_dependencies(
                [
                    Task(
                        id="task-1",
                        title=f"Generate {scenario} loss log",
                        description="Create a deterministic experiment loss log for diagnosis.",
                        tool_name="generate_diagnostic_loss_log",
                        tool_args={
                            "scenario": scenario,
                            "path": f"experiment_runs/diagnostics/{scenario}_loss.jsonl",
                            "epochs": 40,
                        },
                    ),
                    Task(
                        id="task-2",
                        title="Parse diagnostic loss log",
                        description="Detect NaN, divergence, plateau, or convergence patterns.",
                        tool_name="parse_loss_log",
                        tool_args={
                            "path": f"experiment_runs/diagnostics/{scenario}_loss.jsonl",
                            "output_path": (
                                f"experiment_runs/diagnostics/{scenario}_parsed_loss_metrics.json"
                            ),
                        },
                    ),
                    Task(
                        id="task-3",
                        title="Diagnose loss failure",
                        description="Convert parsed metrics into root-cause hypotheses.",
                        tool_name="diagnose_loss_failure",
                        tool_args={
                            "parsed_metrics_path": (
                                f"experiment_runs/diagnostics/{scenario}_parsed_loss_metrics.json"
                            ),
                            "output_path": (
                                f"experiment_runs/diagnostics/{scenario}_loss_diagnosis.json"
                            ),
                        },
                    ),
                    Task(
                        id="task-4",
                        title="Write failure diagnosis report",
                        description="Write a markdown report with suggested next actions.",
                        tool_name="write_failure_diagnosis_report",
                        tool_args={
                            "diagnosis_path": (
                                f"experiment_runs/diagnostics/{scenario}_loss_diagnosis.json"
                            ),
                            "report_path": f"reports/{scenario}_diagnosis_report.md",
                        },
                    ),
                ]
            )

        if "poisson" in goal or "pinn" in goal:
            return self._with_dependencies(
                [
                    Task(
                        id="task-1",
                        title="Run Poisson PINN experiment",
                        description="Run a deterministic Poisson PINN-style optimization.",
                        tool_name="run_poisson_pinn",
                        tool_args={
                            "output_dir": "experiment_runs/poisson_pinn",
                            "epochs": 80,
                            "learning_rate": 0.01,
                            "collocation_points": 32,
                        },
                    ),
                    Task(
                        id="task-2",
                        title="Parse Poisson PINN loss log",
                        description="Parse generated JSONL loss logs and summarize convergence.",
                        tool_name="parse_loss_log",
                        tool_args={"path": "experiment_runs/poisson_pinn/poisson_pinn_loss.jsonl"},
                    ),
                    Task(
                        id="task-3",
                        title="Write Poisson PINN report",
                        description="Write a markdown report from experiment metrics.",
                        tool_name="write_experiment_report",
                        tool_args={
                            "metrics_path": "experiment_runs/poisson_pinn/poisson_pinn_metrics.json",
                            "parsed_metrics_path": "experiment_runs/poisson_pinn/parsed_loss_metrics.json",
                            "report_path": "reports/poisson_pinn_report.md",
                        },
                    ),
                ]
            )

        if "loss" in goal:
            return self._with_dependencies(
                [
                    Task(
                        id="task-1",
                        title="Inspect project files",
                        description="List files before looking for experiment logs.",
                        tool_name="list_files",
                        tool_args={"path": "."},
                    ),
                    Task(
                        id="task-2",
                        title="Parse loss log",
                        description="Parse a training log and summarize loss trends.",
                        tool_name="parse_log",
                        tool_args={"path": "logs/train.log"},
                    ),
                    Task(
                        id="task-3",
                        title="Write loss report",
                        description="Write a simple report about the loss analysis.",
                        tool_name="write_report",
                        tool_args={
                            "path": "reports/loss_report.md",
                            "content": "# Loss Analysis Report\n\nMock loss parsing completed.\n",
                        },
                    ),
                ]
            )

        if "readme" in goal:
            return self._with_dependencies(
                [
                    Task(
                        id="task-1",
                        title="Inspect project files",
                        description="List files before reading the README.",
                        tool_name="list_files",
                        tool_args={"path": "."},
                    ),
                    Task(
                        id="task-2",
                        title="Read project README",
                        description="Read README.md after inspecting project files.",
                        tool_name="read_file",
                        tool_args={"path": "README.md"},
                    ),
                    Task(
                        id="task-3",
                        title="Write README report",
                        description="Write a simple report after reading the README.",
                        tool_name="write_report",
                        tool_args={
                            "path": "reports/readme_report.md",
                            "content": "# README Review Report\n\nREADME workflow completed.\n",
                        },
                    ),
                ]
            )

        return self._with_dependencies(
            [
                Task(
                    id="task-1",
                    title="Inspect project files",
                    description="Default plan: list project files.",
                    tool_name="list_files",
                    tool_args={"path": "."},
                ),
                Task(
                    id="task-2",
                    title="Write default report",
                    description="Write a minimal report for an unrecognized goal.",
                    tool_name="write_report",
                    tool_args={
                        "path": "reports/default_report.md",
                        "content": f"# Goal Report\n\nNo specific rule matched this goal: {user_goal}\n",
                    },
                ),
            ]
        )

    def _with_dependencies(self, tasks: list[Task]) -> list[Task]:
        """Make each task depend on the task before it."""
        for index, task in enumerate(tasks):
            if index > 0:
                task.blocked_by = [tasks[index - 1].id]
        return tasks

    def _diagnostic_scenario(self, goal: str) -> str:
        if "nan" in goal:
            return "nan"
        if "divergence" in goal:
            return "divergence"
        return "plateau"
