import { firstStage } from "../format";

export interface PipelineLike {
  chunker?: string | null;
  retriever: string;
  embedder?: string | null;
  mode?: string | null;
  dim?: number | null;
  reranker?: string | null;
  reranker_mode?: string | null;
  label?: string;
}

/** A pipeline as its stages: chunker › first stage › reranker. */
export function Pipeline({ p, size, showNone = true }: { p: PipelineLike; size?: "lg"; showNone?: boolean }) {
  return (
    <span className={`pipeline ${size ?? ""}`}>
      <span className="stage dim">{p.chunker ?? "?"}</span>
      <span className="stage">
        <b>{firstStage(p)}</b>
      </span>
      {p.reranker ? (
        <span className="stage">
          {p.reranker}
          {p.reranker_mode === "image" ? " (image)" : ""}
        </span>
      ) : (
        showNone && <span className="stage dim">no reranker</span>
      )}
    </span>
  );
}

/** Plain-text form for <option>s and tooltips. */
export const pipelineText = (p: PipelineLike) =>
  [p.chunker ?? "?", firstStage(p), p.reranker ? `${p.reranker}${p.reranker_mode === "image" ? " (image)" : ""}` : "no reranker"].join(" › ");
