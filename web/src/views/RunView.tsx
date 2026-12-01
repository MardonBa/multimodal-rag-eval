import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  useQueryResults,
  useRun,
  useRunQueries,
  type GoldItem,
  type Locator,
  type ResultChunk,
} from "../api/client";
import { Status } from "../components/Layout";
import { PageImage, type Overlay } from "../components/PageImage";
import { datasetKey, fmt, fmtCi, fmtMs, shortDataset } from "../format";

export const GOLD = "var(--gold)";
const CHUNK = "var(--accent)";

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
    ["ndcg@10", "nDCG@10"],
    ["evidence_recall@10", "Evidence recall@10"],
    ["mrr", "MRR"],
    ["hit@10", "Hit@10"],
  ];

  return (
    <>
      <div className="crumbs">
        <Link to={`/runs?experiment=${s.experiment ?? ""}`}>{s.experiment}</Link> / run {s.id}
      </div>
      <h1>{s.label.replace(/^vidore_v3_/, "")}</h1>
      <p className="subtitle">
        {shortDataset(datasetKey(s))} · final stage <b>{s.final_stage}</b> · {r.n_queries} queries · {r.hardware} ·{" "}
        <span className={`pill ${s.status === "complete" ? "good" : ""}`}>{s.status}</span>
      </p>
      <div className="grid stats">
        {headline.map(([key, label]) => (
          <div className="card stat" key={key}>
            <div className="label">{label}</div>
            <div className="value">{fmt(r.metrics[key]?.value)}</div>
            <div className="ci">{r.metrics[key]?.ci_low != null ? fmtCi(r.metrics[key]).split(" ").slice(1).join(" ") : " "}</div>
          </div>
        ))}
        {s.lift_ndcg10 && (
          <div className="card stat">
            <div className="label">Rerank lift (nDCG@10)</div>
            <div className={`value ${s.lift_ndcg10.value > 0 ? "pos" : "neg"}`}>
              {s.lift_ndcg10.value > 0 ? "+" : ""}
              {fmt(s.lift_ndcg10.value)}
            </div>
            <div className="ci">{fmtCi(s.lift_ndcg10).split(" ").slice(1).join(" ")}</div>
          </div>
        )}
        {r.timings
          .filter((t) => t.stage === "total" || t.stage === "rerank")
          .map((t) => (
            <div className="card stat" key={t.stage}>
              <div className="label">{t.stage} p50 / p95</div>
              <div className="value">{fmtMs(t.p50_ms)}</div>
              <div className="ci">p95 {fmtMs(t.p95_ms)}</div>
            </div>
          ))}
      </div>

      <h2>Queries</h2>
      <div className="split">
        <div className="card" style={{ padding: 0 }}>
          <div style={{ padding: 10, borderBottom: "1px solid var(--border)" }}>
            <input type="search" placeholder="Filter queries or tags…" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ width: "100%" }} />
            <div className="count" style={{ marginTop: 6 }}>
              {items.length} queries, worst nDCG@10 first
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
    .map((g) => ({ boxes: g.locator.bboxes!, color: GOLD }));
}

export function chunkOverlays(spans: Locator[]): Overlay[] {
  return spans.filter((s) => s.bboxes).map((s) => ({ boxes: s.bboxes!, color: CHUNK }));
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
    <div className="grid" style={{ gap: 16 }}>
      <div className="card">
        <div style={{ fontSize: 15, fontWeight: 600, marginBottom: 6 }}>{d.query.text}</div>
        <div>
          <span className="pill accent">nDCG@10 {fmt(d.query.ndcg10)}</span>
          {d.query.tags.map((t) => (
            <span className="pill" key={t}>
              {t}
            </span>
          ))}
        </div>
        <div className="legend" style={{ marginTop: 10 }}>
          {Object.entries(d.timings_ms).map(([k, v]) => (
            <span key={k}>
              {k} <b>{fmtMs(v)}</b>
            </span>
          ))}
        </div>
      </div>

      <div>
        <h3>Gold evidence ({d.gold.length})</h3>
        <div className="gold-strip">
          {d.gold.map((g, i) => (
            <div className="result" key={i} title={`${g.locator.document} p.${g.locator.page_no}`}>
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
          ))}
        </div>
      </div>

      <div>
        <div className="toolbar" style={{ justifyContent: "space-between" }}>
          <h3 style={{ margin: 0 }}>
            Results · {nRelevant} of {shown.length} relevant
          </h3>
          <div className="legend">
            <span><span className="swatch" style={{ background: "var(--good)" }} />relevant</span>
            <span><span className="swatch" style={{ background: GOLD }} />gold box</span>
            {d.rerank && (
              <select value={stage} onChange={(e) => setStage(e.target.value as "rerank" | "retrieve")}>
                <option value="rerank">After rerank</option>
                <option value="retrieve">First stage</option>
              </select>
            )}
          </div>
        </div>
        <div className="results">
          {shown.map((c) => (
            <ResultCard key={c.chunk_id} c={c} gold={d.gold} onOpen={() => setOpen(c)} />
          ))}
        </div>
      </div>
      {open && <ChunkModal c={open} gold={d.gold} onClose={() => setOpen(null)} />}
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
    <div className={`result ${c.relevant ? "relevant" : ""}`} onClick={onOpen}>
      <div className="head">
        <b>#{c.rank}</b>
        <span className="muted mono">{c.score != null ? c.score.toFixed(3) : ""}</span>
      </div>
      {c.modality === "text" && !c.image_blob ? (
        <div className="snippet">{c.text}</div>
      ) : (
        <PageImage width={320} blob={image} overlays={[...goldOverlays(gold, c.spans), ...chunkOverlays(c.spans)]} />
      )}
      <div className="foot" title={spanLabel(c.spans)}>
        {spanLabel(c.spans)}
      </div>
    </div>
  );
}

export function ChunkModal({ c, gold, onClose }: { c: ResultChunk; gold: GoldItem[]; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <PageImage blob={c.page_image_blob ?? c.image_blob} overlays={[...goldOverlays(gold, c.spans), ...chunkOverlays(c.spans)]} />
        <div className="side">
          <h3>
            Rank {c.rank} · chunk {c.chunk_id}
          </h3>
          <p>
            {c.relevant ? <span className="pill good">relevant</span> : <span className="pill">not relevant</span>}
            <span className="pill">{c.modality}</span>
            {c.score != null && <span className="pill">score {c.score.toFixed(4)}</span>}
          </p>
          <p className="muted">
            {c.spans.map((s, i) => (
              <span key={i} style={{ display: "block" }}>
                {s.document} · page {s.page_no ?? "–"}
                {s.char_start != null ? ` · chars ${s.char_start}–${s.char_end}` : ""}
              </span>
            ))}
          </p>
          {c.text && <pre>{c.text}</pre>}
        </div>
      </div>
    </div>
  );
}
