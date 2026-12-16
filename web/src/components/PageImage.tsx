import { blobUrl } from "../api/client";

export interface Overlay {
  boxes: number[][]; // normalized [x0, y0, x1, y1]
  /** gold: a highlighter swipe (gold evidence); chunk: a dashed outline (the retrieved region). */
  kind: "gold" | "chunk";
}

/** A page image with normalized boxes drawn over it. Thumbnails reserve a 3:4 box until the
 * image loads (CSS `aspect-ratio: auto 3 / 4`), then take the page's real proportions. */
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
  const thumb = width != null;
  if (!blob)
    return (
      <div className={`page ${thumb ? "thumb" : ""}`}>
        <div className="placeholder">{label ?? "No page image"}</div>
      </div>
    );
  return (
    <div className={`page ${thumb ? "thumb" : ""}`}>
      <img src={blobUrl(blob, width)} alt={label ?? "page"} loading="lazy" decoding="async" />
      {overlays.length > 0 && <Boxes overlays={overlays} />}
    </div>
  );
}

function Rects({ overlays }: { overlays: Overlay[] }) {
  return (
    <>
      {overlays.flatMap((o, i) =>
        o.boxes.map(([x0, y0, x1, y1], j) => (
          <rect
            key={`${i}-${j}`}
            className={o.kind}
            x={x0}
            y={y0}
            width={Math.max(x1 - x0, 0.004)}
            height={Math.max(y1 - y0, 0.004)}
            strokeWidth={1.5}
            vectorEffect="non-scaling-stroke"
          />
        )),
      )}
    </>
  );
}

function Boxes({ overlays }: { overlays: Overlay[] }) {
  return (
    <svg viewBox="0 0 1 1" preserveAspectRatio="none">
      <Rects overlays={overlays} />
    </svg>
  );
}
