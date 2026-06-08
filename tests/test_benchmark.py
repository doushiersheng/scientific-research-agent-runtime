from pathlib import Path

from pinn_research_agent.eval.runner import BenchmarkRunner, load_tasks


def test_benchmark_runner_scores_research_agent_tasks() -> None:
    repo = Path(__file__).resolve().parent.parent
    tasks = load_tasks(repo / "benchmarks" / "research_agent_tasks.jsonl")

    rows, metrics = BenchmarkRunner(repo).run(tasks)

    assert len(rows) == 6
    assert metrics.task_completion_rate == 1.0
    assert metrics.tool_coverage_rate == 1.0
    assert metrics.report_coverage_rate == 1.0
    assert metrics.diagnosis_accuracy == 1.0
    assert metrics.approval_block_rate == 1.0
