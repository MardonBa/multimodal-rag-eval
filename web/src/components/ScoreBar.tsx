import type { MetricValue } from "../api/client";

/** A 0-1 score as a bar, with the 95% CI as whiskers. */
export function ScoreBar({ m }: { m: MetricValue | null | undefined }) {
  if (!m) return <div className="bar" />;
  return (
    <div className="bar" title={m.ci_low != null ? `95% CI ${m.ci_low.toFixed(3)}–${m.ci_high?.toFixed(3)}` : undefined}>
      <span style={{ width: `${m.value * 100}%` }} />
      {m.ci_low != null && m.ci_high != null && (
        <i style={{ left: `${m.ci_low * 100}%`, width: `${(m.ci_high - m.ci_low) * 100}%` }} />
      )}
    </div>
  );
}
