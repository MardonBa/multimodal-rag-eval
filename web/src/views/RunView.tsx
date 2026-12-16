import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  type MetricValue,
  useQueryResults,
  useRun,
  useRunQueries,
  type GoldItem,
  type Locator,
  type ResultChunk,
} from "../api/client";
import { Status } from "../components/Layout";
import { PageImage, type Overlay } from "../components/PageImage";
import { Pipeline } from "../components/Pipeline";
import { datasetKey, fmt, fmtMs, shortDataset } from "../format";


export function RunView() {
  const { runId, queryId } = useParams();
  const id = Number(runId);
  const run = useRun(id);
  const queries = useRunQueries(id);
  const navigate = useNavigate();
  const [filter, setFilter] = useState("");

  const items = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    return (queries.data?.items ?? []).filter(
      (q) => !needle || (q.text ?? "").toLowerCase().includes(needle) || q.tags.some((t) => t.includes(needle)),
    );
  }, [queries.data, filter]);

  // Open the worst query by default so the page is never empty.
  useEffect(() => {
    if (!queryId && items.length > 0) navigate(`/runs/${id}/queries/${items[0].query_id}`, { replace: true });
  }, [queryId, items, id, navigate]);

  if (run.isLoading || run.error || !run.data) return <Status loading={run.isLoading} error={run.error} />;
  const r = run.data;
  const s = r.summary;
  const headline: [string, string][] = [
    ["evidence_recall@10", "Evidence recall@10"],
    ["mrr", "MRR"],
    ["hit@10", "Hit@10"],
  ];
  const ndcg = r.metrics["ndcg@10"];
  const ci = (m: MetricValue | undefined | null) => (m?.ci_low != null ? `${fmt(m.ci_low)} – ${fmt(m.ci_high)}` : "\u00a0");

  return (
    <>
      <div className="crumbs">
        <Link to="/runs">Runs</Link> / <Link to={`/runs?experiment=${s.experiment ?? ""}`}>{s.experiment}</Link> / run {s.id}
      </div>
      <div className="run-head">
        <h1>{shortDataset(datasetKey(s))}</h1>
        <Pipeline p={s} size="lg" />
        <div className="facts">
          <span>
            Scored at the <b>{s.final_stage === "rerank" ? "rerank" : "first"}</b> stage
          </span>
          <span>{r.n_queries} queries</span>
          <span>{r.hardware}</span>
          <span className={s.status === "complete" ? "pos" : "neg"}>{s.status}</span>
          <Link to={`/compare?a=${s.id}`}>Compare with another run</Link>
          <Link to={`/playground?pipeline=${s.id}`}>Try in the playground</Link>
        </div>
      </div>
      <div className="metrics">
        <div className="metric lead">
          <div className="label">nDCG@10</div>
          <div className="value">{fmt(ndcg?.value)}</div>
          <div className="ci">{ci(ndcg)}</div>
        </div>
        {headline.map(([key, label]) => (
          <div className="metric" key={key}>
            <div className="label">{label}</div>
            <div className="value">{fmt(r.metrics[key]?.value)}</div>
            <div className="ci">{ci(r.metrics[key])}</div>
          </div>
        ))}
        {s.lift_ndcg10 && (
          <div className="metric">
            <div className="label">Reranker lift</div>
            <div className={`value ${s.lift_ndcg10.value > 0 ? "pos" : "neg"}`}>
              {s.lift_ndcg10.value > 0 ? "+" : ""}
              {fmt(s.lift_ndcg10.value)}
            </div>
            <div className="ci">{ci(s.lift_ndcg10)}</div>
          </div>
        )}
        {r.timings
          .filter((t) => t.stage === "total" || t.stage === "rerank")
          .map((t) => (
            <div className="metric" key={t.stage}>
              <div className="label">{t.stage === "total" ? "Query time" : "Rerank time"}, median</div>
              <div className="value">{fmtMs(t.p50_ms)}</div>
              <div className="ci">p95 {fmtMs(t.p95_ms)}</div>
            </div>
          ))}
      </div>

      <h2>Queries</h2>
      <div className="split">
        <div className="card sticky" style={{ padding: 0 }}>
          <div className="list-head">
            <input type="search" placeholder="Filter by text or tag" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter queries" />
            <div className="count">
              {items.length} queries, lowest nDCG@10 first
            </div>
          </div>
          <div className="query-list">
            <Status loading={queries.isLoading} error={queries.error} />
            {items.map((q) => (
              <div
                key={q.query_id}
                className={`item ${String(q.query_id) === queryId ? "active" : ""}`}
                onClick={() => navigate(`/runs/${id}/queries/${q.query_id}`)}
              >
                <span className="score" style={{ color: scoreColor(q.ndcg10) }}>
                  {fmt(q.ndcg10, 2)}
                </span>
                <span className="text">{q.text}</span>
              </div>
            ))}
          </div>
        </div>
        <div style={{ minWidth: 0 }}>{queryId ? <QueryPanel runId={id} queryId={Number(queryId)} /> : null}</div>
      </div>
    </>
  );
}

const scoreColor = (v: number | null | undefined) =>
  v == null ? "var(--muted)" : v >= 0.7 ? "var(--good)" : v < 0.3 ? "var(--bad)" : "var(--text)";

const samePage = (a: Locator, b: Locator) => a.document === b.document && a.page_no === b.page_no;

export function goldOverlays(gold: GoldItem[], spans: Locator[]): Overlay[] {
  return gold
    .filter((g) => g.locator.bboxes && spans.some((s) => samePage(s, g.locator)))
    .map((g) => ({ boxes: g.locator.bboxes!, kind: "gold" as const }));
}

export function chunkOverlays(spans: Locator[]): Overlay[] {
  return spans.filter((s) => s.bboxes).map((s) => ({ boxes: s.bboxes!, kind: "chunk" as const }));
}

function QueryPanel({ runId, queryId }: { runId: number; queryId: number }) {
  const res = useQueryResults(runId, queryId);
  const [stage, setStage] = useState<"rerank" | "retrieve">("rerank");
  const [open, setOpen] = useState<ResultChunk | null>(null);
  if (res.isLoading || res.error || !res.data) return <Status loading={res.isLoading} error={res.error} />;
  const d = res.data;
  const shown = stage === "rerank" && d.rerank ? d.rerank : d.retrieve;
  const nRelevant = shown.filter((c) => c.relevant).length;

  return (
    <div className="grid" style={{ gap: 22 }}>
      <div className="card">
        <p className="query-title">{d.query.text}</p>
        <div>
          <span className="pill accent">nDCG@10 {fmt(d.query.ndcg10)}</span>
          {d.query.tags.map((t) => (
            <span className="pill" key={t}>
              {t.replace(/_/g, " ")}
            </span>
          ))}
        </div>
        <div className="timings">
          {Object.entries(d.timings_ms).map(([k, v]) => (
            <span key={k}>
              {k.replace("_", " ")} <b>{fmtMs(v)}</b>
            </span>
          ))}
        </div>
      </div>

      <section>
        <div className="section-head">
          <h3>Gold evidence: {d.gold.length} page{d.gold.length === 1 ? "" : "s"}</h3>
          <span className="legend">
            <span><span className="swatch hi" />marked region</span>
          </span>
        </div>
        <div className="gold-strip">
          {d.gold.map((g, i) => (
            <GoldTile key={i} g={g} />
          ))}
        </div>
      </section>

      <section>
        <div className="section-head">
          <h3>
            Results: {nRelevant} of {shown.length} relevant
          </h3>
          <div className="legend">
            <span><span className="swatch good" />relevant</span>
            {d.rerank && (
              <div className="seg" role="group" aria-label="Ranking stage">
                <button aria-pressed={stage === "rerank"} onClick={() => setStage("rerank")}>After rerank</button>
                <button aria-pressed={stage === "retrieve"} onClick={() => setStage("retrieve")}>First stage</button>
              </div>
            )}
          </div>
        </div>
        <div className="results">
          {shown.map((c) => (
            <ResultCard key={c.chunk_id} c={c} gold={d.gold} onOpen={() => setOpen(c)} />
          ))}
        </div>
      </section>
      {open && <ChunkModal c={open} gold={d.gold} onClose={() => setOpen(null)} />}
    </div>
  );
}

export function GoldTile({ g }: { g: GoldItem }) {
  const label = `${g.locator.document} p.${g.locator.page_no ?? "–"}`;
  return (
    <div className="result" title={`${label}, grade ${g.grade}`}>
      <PageImage width={320} blob={g.page_image_blob} overlays={g.locator.bboxes ? [{ boxes: g.locator.bboxes, kind: "gold" }] : []} label={label} />
      <div className="foot">
        p.{g.locator.page_no ?? "–"} · {g.locator.document}
        {g.grade && g.grade > 1 ? `, grade ${g.grade}` : ""}
      </div>
    </div>
  );
}

export function spanLabel(spans: Locator[]) {
  const s = spans[0];
  if (!s) return "";
  return `${s.document}${s.page_no ? ` · p.${s.page_no}` : ""}${spans.length > 1 ? ` +${spans.length - 1}` : ""}`;
}

function ResultCard({ c, gold, onOpen }: { c: ResultChunk; gold: GoldItem[]; onOpen: () => void }) {
  const image = c.image_blob ?? c.page_image_blob;
  return (
    <button type="button" className={`result ${c.relevant ? "relevant" : ""}`} onClick={onOpen} style={{ padding: 0, textAlign: "left", font: "inherit" }}>
      <div className="head">
        <span>
          <span className="rank">{c.rank}</span>
          {c.relevant && <span className="tick">relevant</span>}
        </span>
        <span className="muted">{c.score != null ? c.score.toFixed(3) : ""}</span>
      </div>
      {c.modality === "text" && !image ? (
        <div className="snippet">{c.text}</div>
      ) : (
        <PageImage width={320} blob={image} overlays={[...goldOverlays(gold, c.spans), ...chunkOverlays(c.spans)]} />
      )}
      <div className="foot" title={spanLabel(c.spans)}>
        {spanLabel(c.spans)}
      </div>
    </button>
  );
}

export function ChunkModal({ c, gold, onClose }: { c: ResultChunk; gold: GoldItem[]; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={`Rank ${c.rank}`}>
      <div className="modal" onClick={(e) => e.stopPropagation()} style={{ position: "relative" }}>
        <PageImage blob={c.page_image_blob ?? c.image_blob} overlays={[...goldOverlays(gold, c.spans), ...chunkOverlays(c.spans)]} />
        <div className="side">
          <button className="icon close" onClick={onClose} aria-label="Close">
            ×
          </button>
          <h3>Rank {c.rank}</h3>
          <p>
            {c.relevant ? <span className="pill good">relevant</span> : <span className="pill">not relevant</span>}
            <span className="pill">{c.modality}</span>
            {c.score != null && <span className="pill">score {c.score.toFixed(4)}</span>}
            <span className="pill">chunk {c.chunk_id}</span>
          </p>
          <div className="legend" style={{ marginBottom: 12 }}>
            <span><span className="swatch hi" />gold evidence</span>
            <span><span className="swatch" style={{ border: "1px dashed var(--cyan)" }} />this chunk</span>
          </div>
          <p className="muted">
            {c.spans.map((s, i) => (
              <span key={i} style={{ display: "block" }}>
                {s.document}, page {s.page_no ?? "–"}
                {s.char_start != null ? `, characters ${s.char_start}–${s.char_end}` : ""}
              </span>
            ))}
          </p>
          {c.text && <pre>{c.text}</pre>}
        </div>
      </div>
    </div>
  );
}
