import type { MetricValue, RunSummary } from "./api/client";

export const fmt = (v: number | null | undefined, digits = 3) => (v == null ? "—" : v.toFixed(digits));

export const fmtMs = (ms: number | null | undefined) => {
  if (ms == null) return "—";
  if (ms >= 10_000) return `${(ms / 1000).toFixed(1)} s`;
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms.toFixed(ms < 10 ? 2 : 0)} ms`;
};

export const fmtCi = (m: MetricValue | null | undefined) =>
  m == null ? "—" : m.ci_low == null ? fmt(m.value) : `${fmt(m.value)} [${fmt(m.ci_low)}, ${fmt(m.ci_high)}]`;

/** First-stage label: "embeddinggemma-2 image d768", "bm25 text", "hybrid embeddinggemma-2 image d768 + bm25". */
export const firstStage = (r: { retriever: string; embedder?: string | null; mode?: string | null; dim?: number | null; label?: string }) => {
  const dense = `${r.embedder ?? "dense"} ${r.mode ?? ""} d${r.dim ?? "?"}`;
  if (r.retriever === "dense") return dense;
  if (r.retriever === "hybrid") {
    const depth = r.label?.match(/hybrid\[depth=(\d+)\]/)?.[1];
    return `hybrid ${dense} + bm25${depth ? ` (depth ${depth})` : ""}`;
  }
  return `${r.retriever} ${r.mode ?? ""}`.trim();
};

export const rerankLabel = (r: RunSummary) => (r.reranker ? `${r.reranker}${r.reranker_mode ? ` (${r.reranker_mode})` : ""}` : "none");

export const shortDataset = (slug: string | null | undefined) => (slug ?? "?").replace(/^vidore_v3_/, "");

/** The dataset, plus the query set when a run scored a named (e.g. hand-labeled) one. */
export const datasetKey = (r: { dataset: string | null; query_set: string | null }) =>
  r.query_set ? `${r.dataset ?? "?"} / ${r.query_set}` : (r.dataset ?? "?");
