import * as Plot from "@observablehq/plot";
import { useEffect, useMemo, useRef } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { useExperiments, useRuns, type RunSummary } from "../api/client";
import { Status } from "../components/Layout";
import { pipelineText } from "../components/Pipeline";
import { fmt, fmtCi, fmtMs, datasetKey, shortDataset } from "../format";

// Categorical slots 1-3 of the reference palette (validated all-pairs, both modes); fixed per
// reranker so a filter never repaints a series. A 4th reranker (Jev) gets slot 4.
const RERANKERS = ["none", "bge-reranker-v2-m3", "d1-2b", "jev"];
const LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"];
const DARK = ["#3987e5", "#d95926", "#199e70", "#c98500"];

const isDark = () => window.matchMedia?.("(prefers-color-scheme: dark)").matches;

export function DashboardView() {
  const [params, setParams] = useSearchParams();
  const experiments = useExperiments();
  const experiment = params.get("experiment") ?? "phase1-core";
  const runs = useRuns({ experiment });

  const byDataset = useMemo(() => {
    const groups = new Map<string, RunSummary[]>();
    for (const r of runs.data?.items ?? []) {
      if (!r.ndcg10) continue;
      const key = datasetKey(r); // hand-labeled sets get their own chart
      groups.set(key, [...(groups.get(key) ?? []), r]);
    }
    return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [runs.data]);
  const scored = (runs.data?.items ?? []).filter((r) => r.ndcg10);
  const present = new Set(scored.map((r) => r.reranker ?? "none"));
  const chunkers = new Set(scored.map((r) => r.chunker));
  const chunker = chunkers.size === 1 ? [...chunkers][0] : null;

  return (
    <>
      <h1>How each pipeline ranks</h1>
      <p className="subtitle">
        nDCG@10 for every pipeline in an experiment, one chart per dataset. Lines show the 95% bootstrap interval; where
        two lines overlap, the difference may be noise. Click a dot to open its run.
      </p>
      <div className="toolbar">
        <select value={experiment} onChange={(e) => setParams({ experiment: e.target.value }, { replace: true })} aria-label="Experiment">
          {experiments.data?.map((e) => (
            <option key={e.name} value={e.name}>
              {e.name} ({e.complete} runs)
            </option>
          ))}
        </select>
        <Legend present={present} />
        {chunker && <span className="count">All runs use {chunker} chunks.</span>}
      </div>
      <Status loading={runs.isLoading} error={runs.error} empty={runs.isSuccess && byDataset.length === 0 && "This experiment has no scored runs yet."} />
      {byDataset.map(([dataset, rs]) => (
        <DatasetChart key={dataset} dataset={dataset} runs={rs} hideChunker={!!chunker} />
      ))}
    </>
  );
}

function Legend({ present }: { present: Set<string> }) {
  const colors = isDark() ? DARK : LIGHT;
  return (
    <div className="legend">
      {RERANKERS.map((r, i) => present.has(r) && (
        <span key={r}>
          <span className="swatch" style={{ background: colors[i] }} />
          {r === "none" ? "no reranker" : r}
        </span>
      ))}
    </div>
  );
}

interface Row {
  id: number;
  label: string;
  reranker: string;
  value: number;
  lo: number;
  hi: number;
  n: number | null | undefined;
  p50: number | null | undefined;
  run: RunSummary;
}

function DatasetChart({ dataset, runs, hideChunker }: { dataset: string; runs: RunSummary[]; hideChunker: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const rows: Row[] = useMemo(
    () =>
      runs
        .map((r) => ({
          id: r.id,
          label: `${(hideChunker ? pipelineText(r).split(" › ").slice(1).join(" › ") : pipelineText(r)).replace(/ › no reranker$/, "")}  #${r.id}`,
          reranker: r.reranker ?? "none",
          value: r.ndcg10!.value,
          lo: r.ndcg10!.ci_low ?? r.ndcg10!.value,
          hi: r.ndcg10!.ci_high ?? r.ndcg10!.value,
          n: r.ndcg10!.n,
          p50: r.total_p50_ms,
          run: r,
        }))
        .sort((a, b) => b.value - a.value),
    [runs, hideChunker],
  );

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const dark = isDark();
    const ink = dark ? "#8d97a5" : "#5b6675";
    const chart = Plot.plot({
      width: Math.max(640, el.clientWidth),
      height: 26 * rows.length + 40,
      marginLeft: Math.min(520, 16 + 6.1 * Math.max(...rows.map((r) => r.label.length))),
      marginRight: 24,
      style: { background: "transparent", color: ink, fontSize: "12px", fontFamily: "var(--cond)" },
      x: {
        // Zoom to the data: intervals are what matter here, and they are a few hundredths wide.
        domain: [
          Math.max(0, Math.floor((Math.min(...rows.map((r) => r.lo)) - 0.02) * 20) / 20),
          Math.min(1, Math.ceil((Math.max(...rows.map((r) => r.hi)) + 0.01) * 20) / 20),
        ],
        grid: true,
        label: "nDCG@10 →",
        labelAnchor: "right",
      },
      y: { domain: rows.map((r) => r.label), label: null, tickSize: 0 },
      color: { domain: RERANKERS, range: dark ? DARK : LIGHT },
      marks: [
        Plot.ruleY(rows, { y: "label", x1: "lo", x2: "hi", stroke: "reranker", strokeWidth: 2, strokeOpacity: 0.45 }),
        Plot.dot(rows, {
          y: "label",
          x: "value",
          fill: "reranker",
          r: 4.5,
          stroke: dark ? "#171b21" : "#ffffff",
          strokeWidth: 2,
        }),
        Plot.tip(
          rows,
          Plot.pointerY({
            y: "label",
            x: "value",
            title: (d: Row) =>
              `Run ${d.id}\n${pipelineText(d.run)}\nnDCG@10 ${fmtCi(d.run.ndcg10)}\n${d.n ?? "?"} queries, median query time ${fmtMs(d.p50)}`,
          }),
        ),
      ],
    });
    chart.addEventListener("click", () => {
      const picked = (chart as unknown as { value?: Row }).value;
      if (picked) navigate(`/runs/${picked.id}`);
    });
    el.replaceChildren(chart);
    return () => chart.remove();
  }, [rows, navigate]);

  const best = rows[0];
  return (
    <section className="ds-section">
      <div className="ds-head">
        <div>
          <h2>{shortDataset(dataset)}</h2>
          <span className="count">
            {rows.length} pipelines{best?.n ? `, ${best.n} queries` : ""}
          </span>
        </div>
        {best && (
          <div className="best">
            <b>{fmt(best.value)}</b>
            best: <Link to={`/runs/${best.id}`}>{pipelineText(best.run)}</Link>
          </div>
        )}
      </div>
      <div className="card chart-card">
        <div ref={ref} style={{ cursor: "pointer" }} />
      </div>
    </section>
  );
}
