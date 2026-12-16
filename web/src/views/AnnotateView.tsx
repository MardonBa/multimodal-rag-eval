import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { send, useDatasets, type QuerySetSummary } from "../api/client";
import { Status } from "../components/Layout";

/** Pick or create a hand-labeled query set. */
export function AnnotateView() {
  const datasets = useDatasets();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [dataset, setDataset] = useState("");
  const [slug, setSlug] = useState("hand-v1");
  const [error, setError] = useState<string | null>(null);

  const create = async () => {
    setError(null);
    try {
      const { id } = await send<{ id: number }>("POST", "/api/annotation/query-sets", { dataset, slug });
      await qc.invalidateQueries({ queryKey: ["datasets"] });
      navigate(`/annotate/${id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const sets = (datasets.data ?? []).flatMap((d) => d.query_sets);
  const mine = sets.filter((s) => s.editable);

  return (
    <>
      <h1>Annotate</h1>
      <p className="subtitle">
        Hand-labeled query sets: write queries, then mark their evidence on the dataset's pages (boxes, text spans or whole
        pages). Benchmark sets are read-only.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1fr) minmax(280px, 360px)", alignItems: "start" }}>
        <div>
          <h2 style={{ marginTop: 0 }}>Your query sets</h2>
          <Status loading={datasets.isLoading} error={datasets.error} />
          {datasets.isSuccess && mine.length === 0 && <div className="card muted">You have no hand-labeled sets yet. Create one with the form on the right.</div>}
          {mine.length > 0 && <SetTable sets={mine} onOpen={(id) => navigate(`/annotate/${id}`)} />}
          <h2>Benchmark query sets</h2>
          <SetTable sets={sets.filter((s) => !s.editable)} />
        </div>
        <div className="card">
          <h3>New query set</h3>
          <label className="field">
            Dataset
            <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
              <option value="">Choose…</option>
              {datasets.data?.map((d) => (
                <option key={d.slug} value={d.slug}>
                  {d.slug} ({d.pages.toLocaleString()} pages)
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Slug
            <input value={slug} onChange={(e) => setSlug(e.target.value)} placeholder="hand-v1" />
          </label>
          {error && <div className="error-inline">{error}</div>}
          <button className="primary" disabled={!dataset || !slug} onClick={create}>
            Create and open
          </button>
          <p className="muted" style={{ fontSize: 12 }}>
            The set lives inside the dataset and uses its pages, so it can be scored with the dataset's existing indexes.
          </p>
        </div>
      </div>
    </>
  );
}

function SetTable({ sets, onOpen }: { sets: QuerySetSummary[]; onOpen?: (id: number) => void }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Dataset</th>
            <th>Set</th>
            <th className="num">Queries</th>
            <th className="num">Labeled</th>
            <th>Source</th>
          </tr>
        </thead>
        <tbody>
          {sets.map((s) => (
            <tr key={s.id} className={onOpen ? "clickable" : ""} onClick={() => onOpen?.(s.id)}>
              <td>{s.dataset}</td>
              <td>{onOpen ? <Link to={`/annotate/${s.id}`}>{s.slug}</Link> : s.slug}</td>
              <td className="num">{s.queries}</td>
              <td className="num">
                {s.labeled}
                {s.queries ? <span className="muted"> ({Math.round((100 * s.labeled) / s.queries)}%)</span> : null}
              </td>
              <td>
                <span className={`pill ${s.editable ? "accent" : ""}`}>{s.source}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
