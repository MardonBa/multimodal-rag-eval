import * as Plot from "@observablehq/plot";
import { useEffect, useMemo, useRef } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { useRun, useRunQueries, useRuns, type RunSummary } from "../api/client";
import { Status } from "../components/Layout";
import { Pipeline, pipelineText } from "../components/Pipeline";
import { datasetKey, fmt, shortDataset } from "../format";

/** Paired comparison of two runs on the same queries: per-query nDCG@10 deltas, a bootstrap CI
 * of the mean delta, and the queries that differ most. */
export function CompareView() {
  const [params, setParams] = useSearchParams();
  const a = Number(params.get("a")) || undefined;
  const b = Number(params.get("b")) || undefined;
  const runs = useRuns({});
  const all = runs.data?.items ?? [];
  const runA = all.find((r) => r.id === a);
  const runB = all.find((r) => r.id === b);

  const set = (key: "a" | "b", id: string) => {
    const next = new URLSearchParams(params);
    if (id) next.set(key, id);
    else next.delete(key);
    setParams(next, { replace: true });
  };

  // B's choices: completed runs scored on the same dataset and query set as A.
  const partners = useMemo(
    () => all.filter((r) => r.status === "complete" && r.ndcg10 && (!runA || (datasetKey(r) === datasetKey(runA) && r.id !== runA.id))),
    [all, runA],
  );
  const choicesA = useMemo(() => all.filter((r) => r.status === "complete" && r.ndcg10), [all]);

  return (
    <>
      <h1>Compare runs</h1>
      <p className="subtitle">
        Two runs on the same queries, compared query by query. The difference in nDCG@10 comes with a 95% bootstrap
        interval, so you can tell a real gap from noise.
      </p>
      <Status loading={runs.isLoading} error={runs.error} />
      {runs.isSuccess && (
        <div className="compare-head">
          <RunPicker tag="A" value={a} runs={choicesA} onChange={(id) => set("a", id)} run={runA} />
          <span className="vs">vs</span>
          <RunPicker tag="B" value={b} runs={partners} onChange={(id) => set("b", id)} run={runB} disabled={!runA} />
        </div>
      )}
      {runA && runB ? (
        datasetKey(runA) === datasetKey(runB) ? (
          <Paired a={runA} b={runB} />
        ) : (
          <div className="empty">
            These runs scored different query sets ({datasetKey(runA)} and {datasetKey(runB)}), so there are no queries to pair.
          </div>
        )
      ) : (
        runs.isSuccess && (
          <div className="empty">
            {runA ? "Now pick run B. The list only shows runs scored on the same queries as A." : "Pick run A to start. You can also open a run and choose Compare."}
          </div>
        )
      )}
    </>
  );
}

function RunPicker({
  tag,
  value,
  runs,
  run,
  onChange,
  disabled,
}: {
  tag: "A" | "B";
  value: number | undefined;
  runs: RunSummary[];
  run: RunSummary | undefined;
  onChange: (id: string) => void;
  disabled?: boolean;
}) {
  const groups = useMemo(() => {
    const m = new Map<string, RunSummary[]>();
    for (const r of [...runs].sort((x, y) => (y.ndcg10?.value ?? 0) - (x.ndcg10?.value ?? 0))) {
      const k = shortDataset(datasetKey(r));
      m.set(k, [...(m.get(k) ?? []), r]);
    }
    return [...m.entries()].sort(([x], [y]) => x.localeCompare(y));
  }, [runs]);
  return (
    <div className="card side grid" style={{ gap: 8 }}>
      <label className="field" style={{ margin: 0 }}>
        <span className={tag === "A" ? "tag-a" : "tag-b"} style={{ fontWeight: 600 }}>
          Run {tag}
        </span>
        <select value={value ?? ""} onChange={(e) => onChange(e.target.value)} disabled={disabled}>
          <option value="">{disabled ? "Pick run A first" : "Choose a run"}</option>
          {groups.map(([ds, rs]) => (
            <optgroup key={ds} label={ds}>
              {rs.map((r) => (
                <option key={r.id} value={r.id}>
                  {fmt(r.ndcg10?.value)} · {pipelineText(r)} · run {r.id}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
      </label>
      {run && (
        <div>
          <div className="muted" style={{ fontSize: 13 }}>
            <Link to={`/runs/${run.id}`}>Run {run.id}</Link>, {shortDataset(datasetKey(run))}, {run.experiment}
          </div>
          <Pipeline p={run} />
        </div>
      )}
    </div>
  );
}

interface Pair {
  query_id: number;
  text: string;
  a: number;
  b: number;
  d: number;
}

/** Deterministic PRNG so the interval doesn't change between renders. */
function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function bootstrap(d: number[], n = 4000): [number, number] {
  const rand = mulberry32(0);
  const means = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < d.length; j++) s += d[Math.floor(rand() * d.length)];
    means[i] = s / d.length;
  }
  means.sort();
  return [means[Math.floor(0.025 * n)], means[Math.floor(0.975 * n)]];
}

function Paired({ a, b }: { a: RunSummary; b: RunSummary }) {
  const qa = useRunQueries(a.id);
  const qb = useRunQueries(b.id);
  const detailA = useRun(a.id);
  const navigate = useNavigate();

  const stats = useMemo(() => {
    if (!qa.data || !qb.data) return null;
    const bMap = new Map(qb.data.items.map((q) => [q.query_id, q.ndcg10]));
    const pairs: Pair[] = [];
    for (const q of qa.data.items) {
      const vb = bMap.get(q.query_id);
      if (q.ndcg10 == null || vb == null) continue;
      pairs.push({ query_id: q.query_id, text: q.text ?? "", a: q.ndcg10, b: vb, d: vb - q.ndcg10 });
    }
    if (!pairs.length) return null;
    const d = pairs.map((p) => p.d);
    const mean = d.reduce((x, y) => x + y, 0) / d.length;
    const [lo, hi] = bootstrap(d);
    const eps = 1e-9;
    return {
      pairs,
      mean,
      lo,
      hi,
      bWins: d.filter((x) => x > eps).length,
      aWins: d.filter((x) => x < -eps).length,
      ties: d.filter((x) => Math.abs(x) <= eps).length,
    };
  }, [qa.data, qb.data]);

  if (qa.isLoading || qb.isLoading) return <Status loading />;
  if (qa.error || qb.error) return <Status error={qa.error ?? qb.error} />;
  if (!stats) return <div className="empty">These runs have no scored queries in common.</div>;

  const significant = stats.lo > 0 || stats.hi < 0;
  const leader = stats.mean > 0 ? "B" : "A";
  const sign = (v: number, digits = 3) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${fmt(Math.abs(v), digits)}`;
  const sorted = [...stats.pairs].sort((x, y) => Math.abs(y.d) - Math.abs(x.d));

  return (
    <div className="grid" style={{ gap: 22 }}>
      <div className="metrics">
        <div className="metric lead" style={{ gridColumn: "span 2" }}>
          <div className="label">B minus A, nDCG@10</div>
          <div className="value">{sign(stats.mean)}</div>
          <div className="ci">
            95% interval {sign(stats.lo)} to {sign(stats.hi)}, over {stats.pairs.length} paired queries
          </div>
        </div>
        <div className="metric">
          <div className="label tag-a">Run A</div>
          <div className="value">{fmt(a.ndcg10?.value)}</div>
          <div className="ci">better on {stats.aWins}</div>
        </div>
        <div className="metric">
          <div className="label tag-b">Run B</div>
          <div className="value">{fmt(b.ndcg10?.value)}</div>
          <div className="ci">better on {stats.bWins}</div>
        </div>
        <div className="metric">
          <div className="label">Tied</div>
          <div className="value">{stats.ties}</div>
          <div className="ci">same score</div>
        </div>
      </div>

      <div className="card">
        <p className="verdict">
          {significant
            ? `Run ${leader} is better, by ${fmt(Math.abs(stats.mean))} nDCG@10.`
            : "No clear difference between these runs."}
        </p>
        <p className="muted" style={{ margin: 0, maxWidth: "72ch" }}>
          {significant
            ? `The whole 95% interval is on ${leader}'s side, so the gap is unlikely to be resampling noise.`
            : "The 95% interval includes zero: on these queries, the gap could be noise."}{" "}
          {detailA.data && detailA.data.n_queries !== stats.pairs.length
            ? `Only ${stats.pairs.length} of ${detailA.data.n_queries} queries were scored by both runs.`
            : ""}
        </p>
        <DeltaChart pairs={stats.pairs} />
      </div>

      <section>
        <div className="section-head">
          <h3>Largest differences</h3>
          <span className="count">Click a row to open it in the run that scored lower</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Query</th>
                <th className="num tag-a">A</th>
                <th className="num tag-b">B</th>
                <th className="num">B − A</th>
                <th>Open in</th>
              </tr>
            </thead>
            <tbody>
              {sorted.slice(0, 25).map((p) => (
                <tr key={p.query_id} className="clickable" onClick={() => navigate(`/runs/${p.d > 0 ? a.id : b.id}/queries/${p.query_id}`)}>
                  <td className="wrap" style={{ maxWidth: 640 }}>
                    {p.text}
                  </td>
                  <td className="num">{fmt(p.a, 2)}</td>
                  <td className="num">{fmt(p.b, 2)}</td>
                  <td className={`num ${p.d > 0 ? "tag-b" : "tag-a"}`} style={{ fontWeight: 600 }}>
                    {sign(p.d, 2)}
                  </td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <Link to={`/runs/${a.id}/queries/${p.query_id}`}>A</Link>
                    {" · "}
                    <Link to={`/runs/${b.id}/queries/${p.query_id}`}>B</Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

const isDark = () => window.matchMedia?.("(prefers-color-scheme: dark)").matches;

/** Every query's B−A delta, sorted: bars above zero are B's wins, below are A's. */
function DeltaChart({ pairs }: { pairs: Pair[] }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const dark = isDark();
    const colorA = dark ? "#86a8e6" : "#1f4e8c";
    const colorB = dark ? "#e39a57" : "#b05a12";
    const ink = dark ? "#8d97a5" : "#5b6675";
    const data = [...pairs].sort((x, y) => y.d - x.d).map((p, i) => ({ ...p, i: i + 1 }));
    const chart = Plot.plot({
      width: Math.max(560, el.clientWidth),
      height: 220,
      marginLeft: 48,
      marginBottom: 34,
      style: { background: "transparent", color: ink, fontSize: "12px", fontFamily: "var(--sans)" },
      x: { label: "Queries, sorted by difference", ticks: [], tickSize: 0 },
      y: { label: "B − A", grid: true, domain: [-1, 1], ticks: [-1, -0.5, 0, 0.5, 1] },
      marks: [
        Plot.rectY(data, {
          x1: (d: Pair & { i: number }) => d.i - 0.5,
          x2: (d: Pair & { i: number }) => d.i + 0.5,
          y: "d",
          fill: (d: Pair) => (d.d > 0 ? colorB : colorA),
          inset: data.length > 200 ? 0 : 0.5,
        }),
        Plot.ruleY([0], { stroke: dark ? "#e4e8ed" : "#16202b", strokeWidth: 1 }),
        Plot.tip(
          data,
          Plot.pointerX({
            x: "i",
            y: "d",
            title: (d: Pair) => `${d.text.slice(0, 90)}${d.text.length > 90 ? "…" : ""}\nA ${fmt(d.a, 2)}   B ${fmt(d.b, 2)}   B − A ${d.d > 0 ? "+" : ""}${fmt(d.d, 2)}`,
          }),
        ),
      ],
    });
    el.replaceChildren(chart);
    return () => chart.remove();
  }, [pairs]);
  return (
    <div style={{ marginTop: 14 }}>
      <div className="legend" style={{ marginBottom: 4 }}>
        <span><span className="swatch" style={{ background: isDark() ? "#e39a57" : "#b05a12" }} />B scores higher</span>
        <span><span className="swatch" style={{ background: isDark() ? "#86a8e6" : "#1f4e8c" }} />A scores higher</span>
      </div>
      <div ref={ref} className="chart-card" aria-label="Per-query difference in nDCG@10, sorted" role="img" />
    </div>
  );
}
