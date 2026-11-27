"""`mmrag score` commands (owned by WS-F)."""

from __future__ import annotations

from typing import Annotated

import typer

from mmrag.core.settings import load_settings
from mmrag.db import engine as db

app = typer.Typer(help="Score or rescore runs.", no_args_is_help=True)


@app.command()
def run(
    run_id: int = typer.Argument(..., help="Run to score."),
    policy: Annotated[
        list[str] | None,
        typer.Option("--policy", "-p", help="Relevance policy: page, region or span (repeatable)."),
    ] = None,
    k: Annotated[
        list[int] | None,
        typer.Option("--k", help="Cut-offs (repeatable; default 1 5 10 20)."),
    ] = None,
    seed: int = typer.Option(0, "--seed", help="Bootstrap seed."),
    n_boot: int = typer.Option(1000, "--n-boot", help="Bootstrap resamples."),
    tau: float = typer.Option(0.5, "--tau", help="Coverage threshold for region and span."),
) -> None:
    """Score RUN_ID from its stored results (no model or retrieval calls) into run_metric."""
    from mmrag.score import POLICY_NAMES, score_run
    from mmrag.score.metrics import DEFAULT_KS

    policies = tuple(policy) if policy else POLICY_NAMES
    unknown = [p for p in policies if p not in POLICY_NAMES]
    if unknown:
        raise typer.BadParameter(f"unknown policy {unknown}; choose from {list(POLICY_NAMES)}")
    engine = db.make_engine(load_settings().database_url)
    ks = tuple(k) if k else DEFAULT_KS
    try:
        n = score_run(engine, run_id, policies=policies, seed=seed, n_boot=n_boot, tau=tau, ks=ks)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"run {run_id}: wrote {n} run_metric rows ({', '.join(policies)})")


@app.command()
def show(
    run_id: int = typer.Argument(..., help="Run to show."),
    policy: Annotated[
        list[str] | None, typer.Option("--policy", "-p", help="Only these policies.")
    ] = None,
    tag: str | None = typer.Option(None, "--tag", help="Show the breakdown for a query tag."),
) -> None:
    """Show aggregate metrics (with 95% CIs) for RUN_ID."""
    from mmrag.score import aggregate_rows

    engine = db.make_engine(load_settings().database_url)
    rows = aggregate_rows(engine, run_id, policies=policy or None, tag=tag)
    if not rows:
        typer.echo(f"run {run_id}: no aggregate metrics; run `mmrag score run {run_id}`")
        raise typer.Exit(1)
    typer.echo(f"{'stage':<9}{'policy':<12}{'metric':<18}{'k':>6}  {'value':>7}  95% CI")
    for r in sorted(rows, key=lambda r: (r["policy"], r["stage"], r["metric"], r["k"] or 0)):
        ci = (
            f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
            if r["ci_low"] is not None and r["ci_high"] is not None
            else ""
        )
        extra = f"  p={r['params']['p_value']:.4f}" if "p_value" in r["params"] else ""
        k = "" if r["k"] is None else str(r["k"])
        label = f"{r['policy']}@{r['policy_version']}"
        typer.echo(
            f"{r['stage']:<9}{label:<12}{r['metric']:<18}{k:>6}  {r['value']:>7.4f}  {ci}{extra}"
        )
