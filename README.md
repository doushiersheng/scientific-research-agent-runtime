# Scientific Research Agent Runtime

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-6%20passed-brightgreen)](#tests)
[![Benchmark](https://img.shields.io/badge/benchmark-6%20tasks-brightgreen)](#benchmark)
[![Runtime](https://img.shields.io/badge/runtime-local%20%2B%20deterministic-brightgreen)](#demo)

A local, framework-free agent runtime for scientific experiment automation.

The project focuses on the runtime mechanics behind research agents: goal
planning, task DAG scheduling, tool boundaries, persistent state, failure
recovery, human approval, session memory, analyzer findings, and role-based
multi-agent event collaboration.

The current version includes a lightweight Poisson PINN-style experiment that
runs without third-party dependencies. It also uses demo failure tools for CUDA
OOM and tensor shape mismatch so the recovery layer can be inspected without a
GPU.

## Why This Project

Scientific experiments are rarely one-shot scripts. A research workflow often
needs to:

- plan experiment steps from a high-level goal
- run tasks in dependency order
- parse logs and detect failures
- recover from errors such as CUDA OOM or tensor shape mismatch
- track state across runs
- protect dangerous actions behind human approval
- generate reports and follow-up goals

This project implements those mechanics as a local agent runtime. It is not a
chatbot and does not require an LLM API key.

## Architecture

![Architecture](assets/architecture_en.png)

```mermaid
flowchart TD
    U["User goal"] --> P["PlannerAgent"]
    P --> G["GoalManager"]
    G --> D["Task DAG"]
    D --> S["Scheduler"]
    S --> R["RuntimeLoop"]
    R --> T["ToolRegistry"]
    T --> H["State + Event History"]
    H --> A["RecoveryAgent + AnalyzerAgent"]
    A --> N["Generated Goals"]
    N --> G
```

## Core Features

- Goal-driven planning from a user goal into task objects
- Task DAG scheduling with `blocked_by` dependencies
- Local `ToolRegistry` with audit records and workspace path checks
- Human approval for dangerous tools such as report deletion or overwrite
- JSON-backed persistent state for tasks, history, approvals, memory, and goals
- Externalized recovery skills in `skills/*.json`
- Failure recovery for CUDA OOM and tensor shape mismatch demo events
- Session memory for goals, triggered skills, and approved tools
- Analyzer findings for recurring failure patterns
- Role-based event bus with `PlannerAgent`, `RecoveryAgent`, and `AnalyzerAgent`
- Runtime-generated goals, such as GPU memory optimization after repeated OOMs
- Optional local web dashboard for portfolio demos
- Lightweight Poisson PINN-style experiment runner, loss parser, and report
  generator
- Loss failure diagnosis for NaN, divergence, and plateau patterns
- 6-task benchmark for experiment, diagnosis, recovery, and approval workflows

## Demo

Run from the project root:

```bash
python main.py --goal readme
python main.py --goal poisson_pinn
python main.py --goal diagnose_plateau
python main.py --goal diagnose_divergence
python main.py --goal diagnose_nan
python main.py --goal cuda_oom
python main.py --goal shape_mismatch
python main.py --goal delete_report
```

What each demo shows:

- `readme`: planning, DAG scheduling, file tools, report generation
- `poisson_pinn`: real lightweight experiment run, JSONL loss parsing, report
  generation
- `diagnose_plateau`: detects a stalled loss curve and suggests next actions
- `diagnose_divergence`: detects increasing loss and suggests stabilization
- `diagnose_nan`: detects numerical instability and suggests mitigation
- `cuda_oom`: simulated failure, JSON skill recovery, generated GPU goal
- `shape_mismatch`: simulated tensor failure and diagnostic task generation
- `delete_report`: human approval gate for a dangerous tool

## Web Dashboard

```bash
python web_server.py --port 8765
```

Then open:

```text
http://127.0.0.1:8765
```

The dashboard visualizes the task DAG, event timeline, approvals, runtime
memory, and generated reports.

## Benchmark

Run the benchmark:

```bash
python -m pinn_research_agent.eval.runner --repo . --tasks benchmarks/research_agent_tasks.jsonl
```

Current result:

| Metric | Value |
|---|---:|
| Tasks | 6 |
| Task status pass rate | 100.00% |
| Tool coverage rate | 100.00% |
| Report coverage rate | 100.00% |
| Diagnosis accuracy | 100.00% |
| Approval block rate | 100.00% |

## Project Layout

```text
pinn-research-agent/
  pinn_research_agent/
    agents.py       # role agents and event bus
    analyzer.py     # historical failure findings
    goals.py        # active/completed/generated goal tracking
    models.py       # Task and TaskStatus
    planner.py      # rule-based goal planner
    runtime.py      # execution loop
    scheduler.py    # dependency-aware task scheduling
    skills.py       # JSON skill loader
    state.py        # JSON persistence
    tools.py        # tool registry and local tools
  skills/
    cuda_oom.json
    shape_mismatch.json
  web/
    index.html
    app.js
    styles.css
  docs/
  examples/
  benchmarks/
  assets/
  main.py
  web_server.py
```

## Design Notes

The runtime is intentionally deterministic and standard-library only. This
makes the project easy to run in interviews and easy to test. The Poisson demo
uses a sine-basis PINN-style approximation for a 1D Poisson equation and writes
real loss/metrics artifacts under `experiment_runs/`. The CUDA OOM and shape
mismatch tools are still lightweight failure demos for testing recovery logic.

The important boundary is the `ToolRegistry`: tools are registered explicitly,
paths are constrained to the workspace, calls are audited, and dangerous tools
can be blocked until a human approves the task.

## Current Scope

Implemented:

- local task runtime
- role-based event bus
- failure recovery skills
- approval-gated tools
- persistent state and session memory
- web dashboard
- pytest coverage for scheduler, approval, and recovery behavior
- Poisson PINN-style experiment runner with JSONL loss logs and markdown report
- failure diagnosis reports for NaN, divergence, and plateau loss patterns
- 6-task benchmark covering experiment, diagnosis, recovery, and approval paths

Not yet implemented:

- PyTorch-based PINN training runner
- SQLite persistence

## Roadmap

- Parse real training logs for NaN, plateau, divergence, and loss decrease
- Add PyTorch-based PINN experiments when GPU/runtime setup is available
- Expand tests for web APIs and generated-goal behavior
- Replace JSON persistence with SQLite for long-running sessions
- Expand the benchmark with negative cases and real log fixtures

## Tests

```bash
python -m pytest
```

The current test suite covers dependency-aware scheduling, approval-gated
dangerous tools, failure recovery, the Poisson experiment workflow, loss
diagnosis, and benchmark scoring.
