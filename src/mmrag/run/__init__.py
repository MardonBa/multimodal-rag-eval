"""Experiment config, matrix expansion, runner and latency harness (WS-G).

`load_experiment(path)` -> `expand(experiment)` -> `execute(experiment, engine=..., blobs=...)`.
Component construction and index building go through a `Resolver`
(`DefaultResolver` wires the real workstreams lazily; `FakeResolver` is for tests).
"""

from mmrag.run.executor import RunOutcome, RunSummary, WarmupError, execute, format_summary
from mmrag.run.experiment import Experiment, ExperimentError, load_experiment, parse_experiment
from mmrag.run.plan import Plan, RunSpec, expand, format_plan
from mmrag.run.resolver import DatasetRef, DefaultResolver, Resolver

__all__ = [
    "DatasetRef",
    "DefaultResolver",
    "Experiment",
    "ExperimentError",
    "Plan",
    "Resolver",
    "RunOutcome",
    "RunSpec",
    "RunSummary",
    "WarmupError",
    "execute",
    "expand",
    "format_plan",
    "format_summary",
    "load_experiment",
    "parse_experiment",
]
