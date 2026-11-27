import { blobUrl } from "../api/client";

export interface Overlay {
  boxes: number[][]; // normalized [x0, y0, x1, y1]
  color: string;
}

/** A page image with normalized boxes drawn over it (gold evidence, chunk regions). */
export function PageImage({
  blob,
  overlays = [],
  label,
  width,
}: {
  blob: string | null | undefined;
  overlays?: Overlay[];
  label?: string;
  /** Request a downscaled image (thumbnails); full size when omitted. */
  width?: number;
}) {
  if (!blob) return <div className="page"><div className="placeholder">{label ?? "no page image"}</div></div>;
  return (
    <div className="page">
      <img src={blobUrl(blob, width)} alt={label ?? "page"} loading="lazy" />
      {overlays.length > 0 && (
        <svg viewBox="0 0 1 1" preserveAspectRatio="none">
          {overlays.flatMap((o, i) =>
            o.boxes.map(([x0, y0, x1, y1], j) => (
              <rect
                key={`${i}-${j}`}
                x={x0}
                y={y0}
                width={x1 - x0}
                height={y1 - y0}
                fill={o.color}
                fillOpacity={0.12}
                stroke={o.color}
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
              />
            )),
          )}
        </svg>
      )}
    </div>
  );
}
