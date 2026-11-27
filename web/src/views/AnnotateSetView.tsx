import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  send,
  usePage,
  usePageSearch,
  useQuerySet,
  type AnnotatedQuery,
  type EvidenceIn,
  type ExportResult,
} from "../api/client";
import { BoxCanvas } from "../components/BoxCanvas";
import { Status } from "../components/Layout";
import { PageImage } from "../components/PageImage";

type PageRef = { document: string; page_no: number };
const key = (p: PageRef) => `${p.document}#${p.page_no}`;
const same = (a: PageRef, b: PageRef) => a.document === b.document && a.page_no === b.page_no;

const ANNOTATOR_KEY = "mmrag.annotator";
const readAnnotator = () => {
  try {
    return localStorage.getItem(ANNOTATOR_KEY) ?? "";
  } catch {
    return "";
  }
};

function toEvidence(q: AnnotatedQuery): EvidenceIn[] {
  return q.evidence.map((e) => ({
    document: e.locator.document,
    page_no: e.locator.page_no ?? 1,
    grade: e.grade,
    bboxes: e.locator.bboxes ?? null,
    char_start: e.locator.char_start ?? null,
    char_end: e.locator.char_end ?? null,
    note: e.note ?? null,
  }));
}

/** Comparable form of the editable state, so "unsaved changes" ignores shape-only differences. */
function snapshot(text: string, tags: string, answer: string, evidence: EvidenceIn[]) {
  const ev = evidence.map((e) => [e.document, e.page_no, e.grade ?? 1, e.bboxes ?? null, e.char_start ?? null, e.char_end ?? null, e.note ?? null]);
  const tagList = [...new Set(tags.split(",").map((t) => t.trim()).filter(Boolean))].sort();
  return JSON.stringify([text.trim(), tagList, answer.trim(), ev]);
}

export function AnnotateSetView() {
  const { setId, queryId } = useParams();
  const id = Number(setId);
  const set = useQuerySet(id);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [newText, setNewText] = useState("");
  const [exported, setExported] = useState<ExportResult | null>(null);
  const [busy, setBusy] = useState(false);

  const queries = set.data?.queries ?? [];
  const current = queries.find((q) => String(q.id) === queryId);

  useEffect(() => {
    if (!queryId && queries.length > 0) navigate(`/annotate/${id}/q/${queries[0].id}`, { replace: true });
  }, [queryId, queries, id, navigate]);

  const refresh = () => qc.invalidateQueries({ queryKey: ["query-set", id] });

  const addQuery = async () => {
    if (!newText.trim()) return;
    const { id: qid } = await send<{ id: number }>("POST", `/api/annotation/query-sets/${id}/queries`, { text: newText });
    setNewText("");
    await refresh();
    navigate(`/annotate/${id}/q/${qid}`);
  };

  const exportSet = async () => {
    setBusy(true);
    try {
      setExported(await send<ExportResult>("POST", `/api/annotation/query-sets/${id}/export`));
    } finally {
      setBusy(false);
    }
  };

  if (set.isLoading || set.error || !set.data) return <Status loading={set.isLoading} error={set.error} />;
  const s = set.data.summary;

  return (
    <>
      <div className="crumbs">
        <Link to="/annotate">Annotate</Link> / {s.dataset}
      </div>
      <div className="toolbar" style={{ justifyContent: "space-between" }}>
        <h1 style={{ margin: 0 }}>{s.slug}</h1>
        <div className="toolbar" style={{ margin: 0 }}>
          <span className="count">
            {s.labeled} of {s.queries} queries labeled
          </span>
          <button onClick={exportSet} disabled={busy || s.labeled === 0} title="Write a contract-v1 dataset under data/exports/ and validate it">
            {busy ? "Exporting…" : "Export dataset"}
          </button>
        </div>
      </div>
      {exported && (
        <div className={`card ${exported.valid ? "" : "error"}`} style={{ marginBottom: 12, fontSize: 13 }}>
          {exported.valid ? "Valid export" : "Export failed validation"}: <span className="mono">{exported.path}</span> ·{" "}
          {exported.queries} queries, {exported.qrels} qrels, {exported.pages.toLocaleString()} pages
          {[...exported.errors, ...exported.warnings].map((m) => (
            <div key={m} className="muted">
              {m}
            </div>
          ))}
        </div>
      )}
      {!s.editable && <div className="card muted">This is a {s.source} set: read-only.</div>}
      <div className="annotate">
        <div className="card" style={{ padding: 0 }}>
          {s.editable && (
            <div style={{ padding: 10, borderBottom: "1px solid var(--border)", display: "flex", gap: 6 }}>
              <input
                style={{ flex: 1, minWidth: 0 }}
                placeholder="New query…"
                value={newText}
                onChange={(e) => setNewText(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && addQuery()}
              />
              <button onClick={addQuery} disabled={!newText.trim()}>
                Add
              </button>
            </div>
          )}
          <div className="query-list">
            {queries.length === 0 && <div className="empty">Add the first query above.</div>}
            {queries.map((q) => (
              <div
                key={q.id}
                className={`item ${q.id === current?.id ? "active" : ""}`}
                onClick={() => navigate(`/annotate/${id}/q/${q.id}`)}
              >
                <span className="score" title={`${q.evidence.length} evidence pages`}>
                  {q.evidence.length ? <span className="pos">✓{q.evidence.length}</span> : <span className="muted">—</span>}
                </span>
                <span className="text">
                  <span className="muted mono">{q.external_id}</span> {q.text}
                </span>
              </div>
            ))}
          </div>
        </div>
        {current ? (
          <QueryWorkspace key={current.id} dataset={s.dataset} query={current} editable={s.editable} onSaved={refresh} />
        ) : (
          <div />
        )}
      </div>
    </>
  );
}

function QueryWorkspace({
  dataset,
  query,
  editable,
  onSaved,
}: {
  dataset: string;
  query: AnnotatedQuery;
  editable: boolean;
  onSaved: () => Promise<unknown>;
}) {
  const [text, setText] = useState(query.text ?? "");
  const [tags, setTags] = useState(query.tags.join(", "));
  const [answer, setAnswer] = useState(query.reference_answer ?? "");
  const [evidence, setEvidence] = useState<EvidenceIn[]>(() => toEvidence(query));
  const [annotator, setAnnotator] = useState(readAnnotator);
  const [search, setSearch] = useState(query.text ?? "");
  const [submitted, setSubmitted] = useState(query.text ?? "");
  const [page, setPage] = useState<PageRef | null>(evidence[0] ?? null);
  const [status, setStatus] = useState<{ ok: boolean; msg: string } | null>(null);

  const original = useMemo(
    () => snapshot(query.text ?? "", query.tags.join(", "), query.reference_answer ?? "", toEvidence(query)),
    [query],
  );
  const dirty = snapshot(text, tags, answer, evidence) !== original;

  const save = useCallback(async () => {
    setStatus(null);
    try {
      try {
        localStorage.setItem(ANNOTATOR_KEY, annotator);
      } catch {
        /* storage unavailable: the name just isn't remembered */
      }
      await send("PATCH", `/api/annotation/queries/${query.id}`, {
        text,
        tags: tags.split(",").map((t) => t.trim()).filter(Boolean),
        reference_answer: answer,
      });
      await send("PUT", `/api/annotation/queries/${query.id}/evidence`, { annotator: annotator || null, items: evidence });
      await onSaved();
      setStatus({ ok: true, msg: "Saved" });
    } catch (e) {
      setStatus({ ok: false, msg: e instanceof Error ? e.message : String(e) });
    }
  }, [annotator, answer, evidence, onSaved, query.id, tags, text]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "s") {
        e.preventDefault();
        if (editable) void save();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [save, editable]);

  const item = page ? evidence.find((e) => same(e, page)) : undefined;
  const upsert = (p: PageRef, patch: Partial<EvidenceIn>) =>
    setEvidence((ev) =>
      ev.some((e) => same(e, p))
        ? ev.map((e) => (same(e, p) ? { ...e, ...patch } : e))
        : [...ev, { document: p.document, page_no: p.page_no, grade: 1, bboxes: null, char_start: null, char_end: null, ...patch }],
    );
  const remove = (p: PageRef) => setEvidence((ev) => ev.filter((e) => !same(e, p)));

  return (
    <div className="grid" style={{ gap: 12, minWidth: 0 }}>
      <div className="card grid" style={{ gap: 8 }}>
        <textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} disabled={!editable} placeholder="Query text" />
        <div className="grid" style={{ gridTemplateColumns: "1fr 1fr 180px", gap: 8 }}>
          <input value={tags} onChange={(e) => setTags(e.target.value)} disabled={!editable} placeholder="tags, comma separated (e.g. table, multi_hop)" />
          <input value={answer} onChange={(e) => setAnswer(e.target.value)} disabled={!editable} placeholder="Reference answer (optional)" />
          <input value={annotator} onChange={(e) => setAnnotator(e.target.value)} disabled={!editable} placeholder="Annotator name" />
        </div>
        {editable && (
          <div className="toolbar" style={{ margin: 0 }}>
            <button className="primary" onClick={save} disabled={!dirty}>
              Save
            </button>
            <span className="count">{dirty ? "Unsaved changes · ⌘S" : "All changes saved"}</span>
            {status && <span className={status.ok ? "pos" : "error-inline"}>{status.msg}</span>}
          </div>
        )}
      </div>

      <div className="workbench">
        <div className="grid" style={{ gap: 12, alignContent: "start" }}>
          <div className="card">
            <h3>Evidence ({evidence.length} pages)</h3>
            {evidence.length === 0 && <div className="muted">Find a page on the right, then draw boxes on it or mark the whole page.</div>}
            <div className="evidence-list">
              {evidence.map((e) => (
                <div key={key(e)} className={`evidence ${page && same(e, page) ? "active" : ""}`} onClick={() => setPage(e)}>
                  <div style={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis" }} title={`${e.document} p.${e.page_no}`}>
                    <b>{e.document}</b> p.{e.page_no}
                    <div className="muted" style={{ fontSize: 12 }}>
                      {e.bboxes?.length ? `${e.bboxes.length} box${e.bboxes.length > 1 ? "es" : ""}` : ""}
                      {e.char_start != null ? `${e.bboxes?.length ? " · " : ""}chars ${e.char_start}–${e.char_end}` : ""}
                      {!e.bboxes?.length && e.char_start == null ? "whole page" : ""}
                    </div>
                  </div>
                  {editable && (
                    <div className="toolbar" style={{ margin: 0, gap: 6 }}>
                      <GradeSelect value={e.grade ?? 1} onChange={(g) => upsert(e, { grade: g })} />
                      <button className="icon" title="Remove from evidence" onClick={(ev) => (ev.stopPropagation(), remove(e))}>
                        ×
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
          <div className="card">
            <h3>Find pages</h3>
            <form
              className="toolbar"
              style={{ margin: "0 0 8px" }}
              onSubmit={(e) => {
                e.preventDefault();
                setSubmitted(search);
              }}
            >
              <input type="search" style={{ flex: 1, minWidth: 0 }} value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search page text…" />
              <button type="submit">Search</button>
            </form>
            <SearchHits dataset={dataset} q={submitted} selected={page} evidence={evidence} onPick={setPage} />
          </div>
        </div>
        <div className="card" style={{ minWidth: 0 }}>
          {page ? (
            <PageEditor
              dataset={dataset}
              page={page}
              item={item}
              editable={editable}
              onGo={setPage}
              onBoxes={(boxes) => upsert(page, { bboxes: boxes.length ? boxes : null })}
              onSpan={(span) => upsert(page, span ? { char_start: span[0], char_end: span[1] } : { char_start: null, char_end: null })}
              onMark={() => upsert(page, {})}
              onRemove={() => remove(page)}
            />
          ) : (
            <div className="empty">Pick a page from the search results to label it.</div>
          )}
        </div>
      </div>
    </div>
  );
}

function GradeSelect({ value, onChange }: { value: number; onChange: (g: number) => void }) {
  return (
    <select value={value} onChange={(e) => onChange(Number(e.target.value))} onClick={(e) => e.stopPropagation()} title="Relevance grade">
      <option value={1}>1 · relevant</option>
      <option value={2}>2 · highly</option>
      <option value={3}>3 · critical</option>
    </select>
  );
}

function SearchHits({
  dataset,
  q,
  selected,
  evidence,
  onPick,
}: {
  dataset: string;
  q: string;
  selected: PageRef | null;
  evidence: EvidenceIn[];
  onPick: (p: PageRef) => void;
}) {
  const hits = usePageSearch(dataset, q);
  if (!q.trim()) return <div className="muted">Type words from the page you're looking for.</div>;
  if (hits.isLoading || hits.error) return <Status loading={hits.isLoading} error={hits.error} />;
  if (!hits.data?.length) return <div className="muted">No pages match. Try fewer or different words.</div>;
  return (
    <div className="hits">
      {hits.data.map((h) => {
        const inEvidence = evidence.some((e) => same(e, h));
        return (
          <div
            key={key(h)}
            className={`hit ${selected && same(selected, h) ? "active" : ""} ${inEvidence ? "in-evidence" : ""}`}
            onClick={() => onPick({ document: h.document, page_no: h.page_no })}
          >
            <PageImage blob={h.image_blob} width={200} label={`${h.document} p.${h.page_no}`} />
            <div className="foot">
              {inEvidence && "✓ "}
              {h.document} · p.{h.page_no}
            </div>
            <div className="snippet-sm">{h.snippet.replace(/[«»]/g, "")}</div>
          </div>
        );
      })}
    </div>
  );
}

/** Code-point offsets, matching Python's str indexing on the server. */
const cpLen = (s: string) => Array.from(s).length;

function PageEditor({
  dataset,
  page,
  item,
  editable,
  onGo,
  onBoxes,
  onSpan,
  onMark,
  onRemove,
}: {
  dataset: string;
  page: PageRef;
  item: EvidenceIn | undefined;
  editable: boolean;
  onGo: (p: PageRef) => void;
  onBoxes: (boxes: number[][]) => void;
  onSpan: (span: [number, number] | null) => void;
  onMark: () => void;
  onRemove: () => void;
}) {
  const detail = usePage(dataset, page.document, page.page_no);
  const textRef = useRef<HTMLPreElement>(null);
  const [selection, setSelection] = useState<[number, number] | null>(null);
  const [showText, setShowText] = useState(false);

  const captureSelection = () => {
    const sel = window.getSelection();
    const pre = textRef.current;
    if (!sel || sel.isCollapsed || !pre || !pre.contains(sel.anchorNode) || !pre.contains(sel.focusNode)) {
      setSelection(null);
      return;
    }
    const range = sel.getRangeAt(0);
    const before = document.createRange();
    before.setStart(pre, 0);
    before.setEnd(range.startContainer, range.startOffset);
    const start = cpLen(before.toString());
    setSelection([start, start + cpLen(range.toString())]);
  };

  const d = detail.data;
  const last = d?.page_count ?? undefined;
  return (
    <div className="grid" style={{ gap: 10 }}>
      <div className="toolbar" style={{ margin: 0, justifyContent: "space-between" }}>
        <div className="toolbar" style={{ margin: 0 }}>
          <button className="icon" disabled={page.page_no <= 1} onClick={() => onGo({ ...page, page_no: page.page_no - 1 })} title="Previous page">
            ‹
          </button>
          <b>
            {page.document} · page {page.page_no}
            {last ? <span className="muted"> / {last}</span> : null}
          </b>
          <button className="icon" disabled={!!last && page.page_no >= last} onClick={() => onGo({ ...page, page_no: page.page_no + 1 })} title="Next page">
            ›
          </button>
        </div>
        {editable && (
          <div className="toolbar" style={{ margin: 0 }}>
            {item ? (
              <button onClick={onRemove}>Remove from evidence</button>
            ) : (
              <button className="primary" onClick={onMark}>
                Mark whole page
              </button>
            )}
          </div>
        )}
      </div>
      {editable && <div className="muted" style={{ fontSize: 12 }}>Drag on the page to draw an evidence box. Drawing on a page adds it to the evidence.</div>}
      {detail.isLoading || detail.error ? (
        <Status loading={detail.isLoading} error={detail.error} />
      ) : (
        <>
          {editable ? (
            <BoxCanvas blob={d?.image_blob} boxes={item?.bboxes ?? []} onChange={onBoxes} />
          ) : (
            <PageImage blob={d?.image_blob} overlays={item?.bboxes ? [{ boxes: item.bboxes, color: "var(--gold)" }] : []} />
          )}
          <div>
            <button onClick={() => setShowText((v) => !v)}>{showText ? "Hide page text" : "Show page text (select a span)"}</button>
            {item?.char_start != null && (
              <span className="pill accent" style={{ marginLeft: 8 }}>
                span chars {item.char_start}–{item.char_end}
                {editable && (
                  <button className="link" onClick={() => onSpan(null)}>
                    remove
                  </button>
                )}
              </span>
            )}
          </div>
          {showText && (
            <>
              {editable && (
                <div className="toolbar" style={{ margin: 0 }}>
                  <button className="primary" disabled={!selection} onClick={() => (onSpan(selection), setSelection(null))}>
                    {selection ? `Use selection as span (${selection[0]}–${selection[1]})` : "Select text below to mark a span"}
                  </button>
                </div>
              )}
              <pre ref={textRef} className="page-text" onMouseUp={captureSelection}>
                {d?.text ?? "(no text for this page)"}
              </pre>
            </>
          )}
        </>
      )}
    </div>
  );
}
