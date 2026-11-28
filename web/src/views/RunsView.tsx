import { useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useExperiments, useRuns, type RunSummary } from "../api/client";
import { Status } from "../components/Layout";
import { ScoreBar } from "../components/ScoreBar";
import { firstStage, fmt, fmtCi, fmtMs, datasetKey, rerankLabel, shortDataset } from "../format";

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
      .filter((r) => !needle || r.label.toLowerCase().includes(needle))
      .sort(sorters[sort]);
  }, [runs.data, text, sort]);

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };
  const th = (key: SortKey, label: string) => (
    <th className="sortable num" onClick={() => setSort(key)}>
      {label}
      {sort === key ? " ↓" : ""}
    </th>
  );

  return (
    <>
      <h1>Runs</h1>
      <p className="subtitle">Every stored run. nDCG@10 is the final stage under the page relevance policy, with its 95% CI.</p>
      <div className="toolbar">
        <select value={experiment} onChange={(e) => set("experiment", e.target.value)}>
          <option value="">All experiments</option>
          {experiments.data?.map((e) => (
            <option key={e.name} value={e.name}>
              {e.name} ({e.complete}/{e.runs})
            </option>
          ))}
        </select>
        <select value={dataset} onChange={(e) => set("dataset", e.target.value)}>
          <option value="">All datasets</option>
          {datasets.map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </select>
        <input type="search" placeholder="Filter by pipeline…" value={text} onChange={(e) => setText(e.target.value)} />
        <span className="count">{rows.length} runs</span>
      </div>
      <Status loading={runs.isLoading} error={runs.error} empty={runs.isSuccess && rows.length === 0} />
      {rows.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {th("id", "Run")}
                <th>Dataset</th>
                <th>Chunker</th>
                <th>First stage</th>
                <th>Reranker</th>
                {th("ndcg", "nDCG@10")}
                <th style={{ width: 140 }} />
                {th("lift", "Rerank lift")}
                <th className="num">Queries</th>
                {th("latency", "p50 total")}
                <th>Device</th>
                <th>Experiment</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className="clickable" onClick={() => navigate(`/runs/${r.id}`)}>
                  <td className="num mono">{r.id}</td>
                  <td>{shortDataset(datasetKey(r))}</td>
                  <td>{r.chunker}</td>
                  <td>{firstStage(r)}</td>
                  <td>{rerankLabel(r)}</td>
                  <td className="num" title={fmtCi(r.ndcg10)}>
                    {fmt(r.ndcg10?.value)}
                  </td>
                  <td>
                    <ScoreBar m={r.ndcg10} />
                  </td>
                  <td className={`num ${(r.lift_ndcg10?.value ?? 0) > 0 ? "pos" : r.lift_ndcg10 ? "neg" : ""}`}>
                    {r.lift_ndcg10 ? `${r.lift_ndcg10.value > 0 ? "+" : ""}${fmt(r.lift_ndcg10.value)}` : "—"}
                  </td>
                  <td className="num">{r.ndcg10?.n ?? "—"}</td>
                  <td className="num">{fmtMs(r.total_p50_ms)}</td>
                  <td>
                    <span className="pill">{r.device}</span>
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
