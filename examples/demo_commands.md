# Demo Commands

Run these commands from the project root.

## README Demo

```bash
python main.py --goal readme
```

Shows goal-driven planning, task DAG scheduling, file tools, report writing, persistent state, and event history.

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
