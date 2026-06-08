# Demo Commands

Run these commands from the project root.

## README Demo

```bash
python main.py --goal readme
```

Shows goal-driven planning, task DAG scheduling, file tools, report writing, persistent state, and event history.

## Poisson PINN Experiment Demo

```bash
python main.py --goal poisson_pinn
```

Runs a lightweight deterministic Poisson PINN-style experiment, writes JSONL
loss logs under `experiment_runs/`, parses convergence metrics, and generates a
markdown report under `reports/`.

## Failure Diagnosis Demos

```bash
python main.py --goal diagnose_plateau
python main.py --goal diagnose_divergence
python main.py --goal diagnose_nan
```

Generates deterministic failure-pattern loss logs, parses the curves, classifies
the failure mode, and writes diagnosis reports with recommended next actions.

## Benchmark

```bash
python -m pinn_research_agent.eval.runner --repo . --tasks benchmarks/research_agent_tasks.jsonl
```

Evaluates experiment execution, diagnosis accuracy, recovery skill activation,
report generation, and approval blocking.

## CUDA OOM Demo

```bash
python main.py --goal cuda_oom
```

Simulates a CUDA out-of-memory failure, triggers `skills/cuda_oom.json`, creates recovery tasks, and may generate the higher-level goal `optimize GPU memory usage`.

## Shape Mismatch Demo

```bash
python main.py --goal shape_mismatch
```

Simulates a tensor shape mismatch, triggers `skills/shape_mismatch.json`, and creates an `inspect_tensor_shape` diagnostic task.

## Delete Report Demo

```bash
python main.py --goal delete_report
```

Shows the human approval system. The dangerous `delete_report` tool is blocked until `approve_task(...)` is called.
