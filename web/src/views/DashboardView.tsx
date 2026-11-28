import * as Plot from "@observablehq/plot";
import { useEffect, useMemo, useRef } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useExperiments, useRuns, type RunSummary } from "../api/client";
import { Status } from "../components/Layout";
import { firstStage, fmt, fmtCi, fmtMs, datasetKey, rerankLabel, shortDataset } from "../format";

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

  return (
    <>
      <h1>Dashboard</h1>
      <p className="subtitle">
        nDCG@10 per pipeline with its 95% bootstrap CI, final stage, page relevance policy. Click a dot to open the run.
      </p>
      <div className="toolbar">
        <select value={experiment} onChange={(e) => setParams({ experiment: e.target.value }, { replace: true })}>
          {experiments.data?.map((e) => (
            <option key={e.name} value={e.name}>
              {e.name} ({e.complete} runs)
            </option>
          ))}
        </select>
        <Legend />
      </div>
      <Status loading={runs.isLoading} error={runs.error} empty={runs.isSuccess && byDataset.length === 0} />
      {byDataset.map(([dataset, rs]) => (
        <DatasetChart key={dataset} dataset={dataset} runs={rs} />
      ))}
    </>
  );
}

function Legend() {
  const colors = isDark() ? DARK : LIGHT;
  return (
    <div className="legend">
      {RERANKERS.slice(0, 3).map((r, i) => (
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

function DatasetChart({ dataset, runs }: { dataset: string; runs: RunSummary[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const rows: Row[] = useMemo(
    () =>
      runs
        .map((r) => ({
          id: r.id,
          label: `${r.chunker} · ${firstStage(r)}${r.reranker ? ` → ${r.reranker}${r.reranker_mode === "image" ? " (img)" : ""}` : ""} · #${r.id}`,
          reranker: r.reranker ?? "none",
          value: r.ndcg10!.value,
          lo: r.ndcg10!.ci_low ?? r.ndcg10!.value,
          hi: r.ndcg10!.ci_high ?? r.ndcg10!.value,
          n: r.ndcg10!.n,
          p50: r.total_p50_ms,
          run: r,
        }))
        .sort((a, b) => b.value - a.value),
    [runs],
  );

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const dark = isDark();
    const ink = dark ? "#c3c2b7" : "#52514e";
    const chart = Plot.plot({
      width: Math.max(640, el.clientWidth),
      height: 26 * rows.length + 40,
      marginLeft: 420,
      marginRight: 24,
      style: { background: "transparent", color: ink, fontSize: "12px" },
      x: { domain: [0, 1], grid: true, label: "nDCG@10 →", labelAnchor: "right" },
      y: { domain: rows.map((r) => r.label), label: null, tickSize: 0 },
      color: { domain: RERANKERS, range: dark ? DARK : LIGHT },
      marks: [
        Plot.ruleY(rows, { y: "label", x1: "lo", x2: "hi", stroke: "reranker", strokeWidth: 2, strokeOpacity: 0.45 }),
        Plot.dot(rows, {
          y: "label",
          x: "value",
          fill: "reranker",
          r: 4.5,
          stroke: dark ? "#1a1a19" : "#fcfcfb",
          strokeWidth: 2,
        }),
        Plot.tip(
          rows,
          Plot.pointerY({
            y: "label",
            x: "value",
            title: (d: Row) =>
              `Run ${d.id}\n${d.label}\nnDCG@10 ${fmtCi(d.run.ndcg10)}\nqueries ${d.n ?? "?"} · p50 total ${fmtMs(d.p50)}`,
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
    <div className="card chart-card">
      <div className="toolbar" style={{ justifyContent: "space-between", marginBottom: 4 }}>
        <h2 style={{ margin: 0 }}>{shortDataset(dataset)}</h2>
        <span className="count">
          {rows.length} runs · best {fmt(best?.value)} ({best ? rerankLabel(best.run) : ""})
        </span>
      </div>
      <div ref={ref} style={{ cursor: "pointer" }} />
    </div>
  );
}
