import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  runPlaygroundQuery,
  usePlaygroundPipelines,
  usePlaygroundQueries,
  type GoldItem,
  type PlaygroundChunk,
  type PlaygroundPipeline,
  type PlaygroundQueryIn,
  type PlaygroundResults,
} from "../api/client";
import { Status } from "../components/Layout";
import { PageImage } from "../components/PageImage";
import { fmt, fmtMs, shortDataset } from "../format";
import { ChunkModal, GOLD, chunkOverlays, goldOverlays, spanLabel } from "./RunView";

/** "dense · embeddinggemma-2 image d768 → d1-2b (text)" */
function pipelineLabel(p: PlaygroundPipeline) {
  const first = p.retriever === "hybrid" ? `hybrid ${p.embedder ?? ""} ${p.mode ?? ""} d${p.dim ?? "?"} + bm25` : p.retriever === "dense" ? `${p.embedder ?? "dense"} ${p.mode ?? ""} d${p.dim ?? "?"}` : `${p.retriever} ${p.mode ?? ""}`;
  const rr = p.reranker ? ` → ${p.reranker}${p.reranker_mode ? ` (${p.reranker_mode})` : ""}` : "";
  return `${p.chunker ?? "?"} · ${first}${rr}`;
}

/** What the first query on a cold pipeline will load. */
function coldParts(p: PlaygroundPipeline) {
  const parts = [p.embedder, p.reranker].filter(Boolean) as string[];
  return parts.length ? parts.join(" and ") : `the ${p.retriever} index`;
}

export function PlaygroundView() {
  const pipes = usePlaygroundPipelines();
  const [params, setParams] = useSearchParams();
  const qc = useQueryClient();

  const datasets = useMemo(() => [...new Set((pipes.data ?? []).map((p) => p.dataset))], [pipes.data]);
  const pipelineId = Number(params.get("pipeline")) || undefined;
  const selected = pipes.data?.find((p) => p.id === pipelineId || p.run_ids.includes(pipelineId ?? -1));
  const dataset = params.get("dataset") ?? selected?.dataset ?? datasets[0];
  const inDataset = (pipes.data ?? []).filter((p) => p.dataset === dataset);

  const [text, setText] = useState("");
  const [queryId, setQueryId] = useState<number | null>(null);
  const [k, setK] = useState(10);
  const [pick, setPick] = useState("");
  const options = usePlaygroundQueries(dataset, pick);

  const run = useMutation({
    mutationFn: (body: PlaygroundQueryIn) => runPlaygroundQuery(body),
    onSettled: () => qc.invalidateQueries({ queryKey: ["playground-pipelines"] }),
  });

  // Default to the dataset's first runnable pipeline.
  useEffect(() => {
    if (!pipes.data || (selected && selected.dataset === dataset)) return;
    const first = inDataset.find((p) => p.supported);
    if (first) setParams({ dataset: dataset ?? "", pipeline: String(first.id) }, { replace: true });
  }, [pipes.data, selected, dataset, inDataset, setParams]);

  if (pipes.isLoading || pipes.error) return <Status loading={pipes.isLoading} error={pipes.error} />;
  if (!pipes.data?.length)
    return <div className="empty">No completed runs yet. The playground runs the pipelines of completed runs (`mmrag run`).</div>;

  const submit = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!selected) return;
    run.mutate(queryId != null ? { pipeline: selected.id, query_id: queryId, k } : { pipeline: selected.id, query: text, k });
  };

  return (
    <>
      <h1>Playground</h1>
      <p className="subtitle">
        Ask anything of a pipeline from a completed run. Nothing is written: these queries are not benchmark runs.
      </p>
      <div className="split">
        <form className="card playground-form" onSubmit={submit}>
          <label className="field">
            Dataset
            <select value={dataset} onChange={(e) => setParams({ dataset: e.target.value })}>
              {datasets.map((d) => (
                <option key={d} value={d}>
                  {shortDataset(d)}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Pipeline ({inDataset.length})
            <select
              value={selected?.id ?? ""}
              onChange={(e) => {
                setParams({ dataset: dataset ?? "", pipeline: e.target.value });
                run.reset();
              }}
            >
              {inDataset.map((p) => (
                <option key={p.id} value={p.id} disabled={!p.supported} title={p.reason ?? undefined}>
                  {pipelineLabel(p)} · nDCG@10 {fmt(p.ndcg10, 2)}
                  {p.supported ? "" : ` (${p.reason})`}
                </option>
              ))}
            </select>
          </label>
          {selected && (
            <div className="count" style={{ marginTop: -4, marginBottom: 10 }}>
              From <Link to={`/runs/${selected.id}`}>run {selected.id}</Link>
              {selected.run_ids.length > 1 ? ` (+${selected.run_ids.length - 1} identical)` : ""} · first stage depth{" "}
              {selected.candidate_k} · {selected.warm ? <span className="pos">loaded</span> : <span>not loaded yet</span>}
            </div>
          )}
          <label className="field">
            Query
            <textarea
              rows={3}
              value={text}
              placeholder="Type a question…"
              onChange={(e) => {
                setText(e.target.value);
                setQueryId(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
              }}
            />
          </label>
          <div className="toolbar" style={{ justifyContent: "space-between" }}>
            <label className="muted" style={{ fontSize: 12 }}>
              top{" "}
              <select value={k} onChange={(e) => setK(Number(e.target.value))}>
                {[5, 10, 20].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <button type="submit" className="primary" disabled={!selected?.supported || run.isPending || (!text.trim() && queryId == null)}>
              {run.isPending ? "Running…" : "Run query"}
            </button>
          </div>

          <h3 style={{ marginTop: 18 }}>Or pick a dataset query</h3>
          <input type="search" placeholder="Filter queries…" value={pick} onChange={(e) => setPick(e.target.value)} style={{ width: "100%" }} />
          <div className="query-list pick-list">
            <Status loading={options.isLoading} error={options.error} />
            {(options.data ?? []).map((q) => (
              <div
                key={q.query_id}
                className={`item ${q.query_id === queryId ? "active" : ""}`}
                title={`${q.query_set} · ${q.external_id} · ${q.n_gold} gold`}
                onClick={() => {
                  setText(q.text ?? "");
                  setQueryId(q.query_id);
                }}
              >
                <span className="text">{q.text}</span>
              </div>
            ))}
            {options.data?.length === 0 && <div className="empty">No matching queries.</div>}
          </div>
        </form>

        <div style={{ minWidth: 0 }}>
          {run.isPending && selected && (
            <div className="card loading-card">
              <span className="spinner" />
              {selected.warm ? "Running the query…" : `Loading ${coldParts(selected)}. The first query on a pipeline can take a while…`}
            </div>
          )}
          {run.error && <div className="card error">{run.error instanceof Error ? run.error.message : "Query failed"}</div>}
          {run.data && !run.isPending && <Results d={run.data} />}
          {!run.data && !run.isPending && !run.error && (
            <div className="empty">Pick a pipeline, type a query (or pick one from the dataset) and run it.</div>
          )}
        </div>
      </div>
    </>
  );
}

const STAGES: [string, string][] = [
  ["model_load", "var(--muted)"],
  ["embed_query", "var(--accent)"],
  ["search", "var(--good)"],
  ["rerank", "var(--gold)"],
];

function TimingBar({ d }: { d: PlaygroundResults }) {
  const parts = STAGES.map(([stage, color]) => ({
    stage,
    color,
    ms: stage === "model_load" ? d.model_load_ms : (d.timings_ms[stage] ?? 0),
  })).filter((p) => p.ms > 0);
  const total = parts.reduce((a, p) => a + p.ms, 0) || 1;
  return (
    <div>
      <div className="timing-bar" role="img" aria-label="stage timings">
        {parts.map((p) => (
          <span key={p.stage} style={{ width: `${(p.ms / total) * 100}%`, background: p.color }} title={`${p.stage} ${fmtMs(p.ms)}`} />
        ))}
      </div>
      <div className="legend" style={{ marginTop: 6, flexWrap: "wrap" }}>
        {parts.map((p) => (
          <span key={p.stage}>
            <span className="swatch" style={{ background: p.color }} />
            {p.stage === "model_load" ? "model load" : p.stage} <b>{fmtMs(p.ms)}</b>
          </span>
        ))}
        <span>
          pipeline total <b>{fmtMs(d.timings_ms.total)}</b>
        </span>
      </div>
      {d.loaded.length > 0 && <div className="count" style={{ marginTop: 4 }}>Loaded this call: {d.loaded.join(", ")}</div>}
    </div>
  );
}

function Results({ d }: { d: PlaygroundResults }) {
  const [stage, setStage] = useState<"rerank" | "retrieve">("rerank");
  const [open, setOpen] = useState<PlaygroundChunk | null>(null);
  const shown = stage === "rerank" && d.rerank ? d.rerank : d.retrieve;
  const hasGold = d.gold.length > 0;
  const nRelevant = shown.filter((c) => c.relevant).length;
  return (
    <div className="grid" style={{ gap: 16 }}>
      <div className="card">
        <div style={{ fontSize: 15, fontWeight: 600, marginBottom: 6 }}>{d.query_text}</div>
        <div style={{ marginBottom: 10 }}>
          <span className="pill">{pipelineLabel(d.pipeline)}</span>
          {d.query ? (
            <>
              <span className="pill good">dataset query {d.query.external_id}</span>
              {d.query.ndcg10 != null && (
                <Link className="pill accent" to={`/runs/${d.pipeline.id}/queries/${d.query.query_id}`}>
                  nDCG@10 in run {d.pipeline.id}: {fmt(d.query.ndcg10)}
                </Link>
              )}
            </>
          ) : (
            <span className="pill">free text: no gold</span>
          )}
        </div>
        <TimingBar d={d} />
      </div>

      {hasGold && (
        <div>
          <h3>Gold evidence ({d.gold.length})</h3>
          <div className="gold-strip">
            {d.gold.map((g, i) => (
              <GoldCard key={i} g={g} />
            ))}
          </div>
        </div>
      )}

      <div>
        <div className="toolbar" style={{ justifyContent: "space-between" }}>
          <h3 style={{ margin: 0 }}>
            Top {shown.length}
            {hasGold ? ` · ${nRelevant} relevant` : ""}
          </h3>
          <div className="legend">
            {hasGold && (
              <>
                <span><span className="swatch" style={{ background: "var(--good)" }} />relevant</span>
                <span><span className="swatch" style={{ background: GOLD }} />gold box</span>
              </>
            )}
            {d.rerank && (
              <select value={stage} onChange={(e) => setStage(e.target.value as "rerank" | "retrieve")}>
                <option value="rerank">After rerank</option>
                <option value="retrieve">First stage</option>
              </select>
            )}
          </div>
        </div>
        {shown.length === 0 ? (
          <div className="empty">No results.</div>
        ) : (
          <div className="results">
            {shown.map((c) => (
              <ResultCard key={c.chunk_id} c={c} gold={d.gold} onOpen={() => setOpen(c)} />
            ))}
          </div>
        )}
      </div>
      {open && <ChunkModal c={open} gold={d.gold} onClose={() => setOpen(null)} />}
    </div>
  );
}

function GoldCard({ g }: { g: GoldItem }) {
  return (
    <div className="result" title={`${g.locator.document} p.${g.locator.page_no}`}>
      <PageImage
        width={320}
        blob={g.page_image_blob}
        overlays={g.locator.bboxes ? [{ boxes: g.locator.bboxes, color: GOLD }] : []}
        label={`${g.locator.document} p.${g.locator.page_no ?? "–"}`}
      />
      <div className="foot">
        {g.locator.document} · p.{g.locator.page_no} · grade {g.grade}
      </div>
    </div>
  );
}

function Movement({ c }: { c: PlaygroundChunk }) {
  if (c.first_stage_rank == null) return null;
  const delta = c.first_stage_rank - c.rank;
  if (delta === 0) return <span className="muted" title="same rank as the first stage">=</span>;
  return (
    <span className={delta > 0 ? "pos" : "neg"} title={`#${c.first_stage_rank} after the first stage`}>
      {delta > 0 ? "▲" : "▼"}
      {Math.abs(delta)}
    </span>
  );
}

function ResultCard({ c, gold, onOpen }: { c: PlaygroundChunk; gold: GoldItem[]; onOpen: () => void }) {
  const image = c.image_blob ?? c.page_image_blob;
  return (
    <div className={`result ${c.relevant ? "relevant" : ""}`} onClick={onOpen}>
      <div className="head">
        <b>
          #{c.rank} <Movement c={c} />
        </b>
        <span className="muted mono">{c.score != null ? c.score.toFixed(3) : ""}</span>
      </div>
      {c.modality === "text" && !c.image_blob && !c.page_image_blob ? (
        <div className="snippet">{c.text}</div>
      ) : (
        <PageImage width={320} blob={image} overlays={[...goldOverlays(gold, c.spans), ...chunkOverlays(c.spans)]} />
      )}
      {c.text && (c.image_blob || c.page_image_blob) && <div className="snippet-sm">{c.text}</div>}
      <div className="foot" title={spanLabel(c.spans)}>
        {spanLabel(c.spans)}
      </div>
    </div>
  );
}
