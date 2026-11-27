import type { MetricValue } from "../api/client";

/** nDCG-style 0-1 value as a bar, with the 95% CI as a faint band. */
export function ScoreBar({ m }: { m: MetricValue | null | undefined }) {
  if (!m) return <div className="bar" />;
  return (
    <div className="bar" title={m.ci_low != null ? `95% CI ${m.ci_low.toFixed(3)}–${m.ci_high?.toFixed(3)}` : undefined}>
      {m.ci_low != null && m.ci_high != null && (
        <i style={{ left: `${m.ci_low * 100}%`, width: `${(m.ci_high - m.ci_low) * 100}%` }} />
      )}
      <span style={{ width: `${m.value * 100}%` }} />
    </div>
  );
}
