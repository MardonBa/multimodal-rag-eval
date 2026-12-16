import { useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useExperiments, useRuns, type RunSummary } from "../api/client";
import { Status } from "../components/Layout";
import { ScoreBar } from "../components/ScoreBar";
import { Pipeline, pipelineText } from "../components/Pipeline";
import { fmt, fmtCi, fmtMs, datasetKey, shortDataset } from "../format";

type SortKey = "id" | "ndcg" | "lift" | "latency";

const sorters: Record<SortKey, (a: RunSummary, b: RunSummary) => number> = {
  id: (a, b) => a.id - b.id,
  ndcg: (a, b) => (b.ndcg10?.value ?? -1) - (a.ndcg10?.value ?? -1),
  lift: (a, b) => (b.lift_ndcg10?.value ?? -9) - (a.lift_ndcg10?.value ?? -9),
  latency: (a, b) => (a.total_p50_ms ?? Infinity) - (b.total_p50_ms ?? Infinity),
};

export function RunsView() {
  const [params, setParams] = useSearchParams();
  const experiment = params.get("experiment") ?? "";
  const dataset = params.get("dataset") ?? "";
  const [text, setText] = useState("");
  const [sort, setSort] = useState<SortKey>("ndcg");
  const [picked, setPicked] = useState<number[]>([]);
  const experiments = useExperiments();
  const runs = useRuns({ experiment: experiment || undefined, dataset: dataset || undefined });
  const navigate = useNavigate();

  const datasets = useMemo(
    () => [...new Set((experiments.data ?? []).flatMap((e) => e.datasets))].sort(),
    [experiments.data],
  );
  const rows = useMemo(() => {
    const needle = text.trim().toLowerCase();
    return (runs.data?.items ?? [])
      .filter((r) => !needle || needle.split(/\s+/).every((w) => `${r.label} ${pipelineText(r)}`.toLowerCase().includes(w)))
      .sort(sorters[sort]);
  }, [runs.data, text, sort]);

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };
  const th = (key: SortKey, label: string) => (
    <th className={`sortable num ${sort === key ? "sorted" : ""}`} onClick={() => setSort(key)} aria-sort={sort === key ? "descending" : undefined}>
      {label}
      {sort === key ? " ↓" : ""}
    </th>
  );
  const toggle = (id: number) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p.slice(-1), id]));

  return (
    <>
      <h1>Runs</h1>
      <p className="subtitle">
        Every stored run, scored by nDCG@10 at its final stage. Tick two runs on the same dataset to compare them.
      </p>
      <div className="toolbar">
        <select value={experiment} onChange={(e) => set("experiment", e.target.value)} aria-label="Experiment">
          <option value="">All experiments</option>
          {experiments.data?.map((e) => (
            <option key={e.name} value={e.name}>
              {e.name} ({e.complete}/{e.runs})
            </option>
          ))}
        </select>
        <select value={dataset} onChange={(e) => set("dataset", e.target.value)} aria-label="Dataset">
          <option value="">All datasets</option>
          {datasets.map((d) => (
            <option key={d} value={d}>
              {shortDataset(d)}
            </option>
          ))}
        </select>
        <input type="search" placeholder="Filter by pipeline, e.g. hybrid bge" value={text} onChange={(e) => setText(e.target.value)} aria-label="Filter by pipeline" />
        <span className="count">{rows.length} runs</span>
        <span style={{ marginLeft: "auto" }} />
        {picked.length > 0 && (
          <span className="count">
            {picked.length === 1 ? "Tick one more run" : `Runs ${picked[0]} and ${picked[1]}`}
          </span>
        )}
        <button className="primary" disabled={picked.length !== 2} onClick={() => navigate(`/compare?a=${picked[0]}&b=${picked[1]}`)}>
          Compare
        </button>
      </div>
      <Status loading={runs.isLoading} error={runs.error} empty={runs.isSuccess && rows.length === 0 && "No runs match these filters."} />
      {rows.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th style={{ width: 28 }} aria-label="Pick to compare" />
                {th("id", "Run")}
                <th>Dataset</th>
                <th>Pipeline</th>
                {th("ndcg", "nDCG@10")}
                <th style={{ width: 130 }} aria-label="nDCG@10 with 95% CI" />
                {th("lift", "Reranker lift")}
                <th className="num">Queries</th>
                {th("latency", "Query time")}
                <th>Experiment</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className={`clickable ${picked.includes(r.id) ? "picked" : ""}`} onClick={() => navigate(`/runs/${r.id}`)}>
                  <td onClick={(e) => e.stopPropagation()}>
                    <input type="checkbox" checked={picked.includes(r.id)} onChange={() => toggle(r.id)} aria-label={`Pick run ${r.id} to compare`} />
                  </td>
                  <td className="num muted">{r.id}</td>
                  <td>{shortDataset(datasetKey(r))}</td>
                  <td className="wrap" title={r.label}>
                    <Pipeline p={r} />
                  </td>
                  <td className="num big" title={fmtCi(r.ndcg10)}>
                    {fmt(r.ndcg10?.value)}
                  </td>
                  <td>
                    <ScoreBar m={r.ndcg10} />
                  </td>
                  <td className={`num ${(r.lift_ndcg10?.value ?? 0) > 0 ? "pos" : r.lift_ndcg10 ? "neg" : "muted"}`}>
                    {r.lift_ndcg10 ? `${r.lift_ndcg10.value > 0 ? "+" : ""}${fmt(r.lift_ndcg10.value)}` : "–"}
                  </td>
                  <td className="num">{r.ndcg10?.n ?? "–"}</td>
                  <td className="num" title={`median end-to-end, ${r.device}`}>
                    {fmtMs(r.total_p50_ms)}
                  </td>
                  <td className="muted">{r.experiment}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
