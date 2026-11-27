import { useRef, useState, type PointerEvent } from "react";
import { blobUrl } from "../api/client";

type Box = number[]; // normalized [x0, y0, x1, y1]

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const MIN_SIZE = 0.006; // ignore accidental clicks (ViDoRe has zero-size boxes from those)

/**
 * A page image you draw evidence boxes on: drag to add a box, click a box's × to remove it.
 * Boxes are normalized to the image (0-1), so they don't depend on display size.
 */
export function BoxCanvas({
  blob,
  boxes,
  onChange,
  readOnlyBoxes = [],
}: {
  blob: string | null | undefined;
  boxes: Box[];
  onChange: (boxes: Box[]) => void;
  readOnlyBoxes?: Box[];
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  const start = useRef<[number, number] | null>(null);

  const point = (e: PointerEvent): [number, number] => {
    const r = ref.current!.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)];
  };
  const down = (e: PointerEvent) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest("button")) return;
    e.preventDefault();
    ref.current!.setPointerCapture(e.pointerId);
    start.current = point(e);
    setDraft([...start.current, ...start.current]);
  };
  const move = (e: PointerEvent) => {
    if (!start.current) return;
    const [x, y] = point(e);
    const [sx, sy] = start.current;
    setDraft([Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)]);
  };
  const up = () => {
    if (draft && draft[2] - draft[0] > MIN_SIZE && draft[3] - draft[1] > MIN_SIZE) {
      onChange([...boxes, draft.map((v) => Math.round(v * 10000) / 10000)]);
    }
    start.current = null;
    setDraft(null);
  };

  if (!blob) return <div className="page"><div className="placeholder">This page has no image; mark it as evidence or select a text span instead.</div></div>;
  return (
    <div ref={ref} className="page box-canvas" onPointerDown={down} onPointerMove={move} onPointerUp={up}>
      <img src={blobUrl(blob)} alt="page" draggable={false} />
      {readOnlyBoxes.map((b, i) => (
        <div key={`ro-${i}`} className="box ref" style={pos(b)} />
      ))}
      {boxes.map((b, i) => (
        <div key={i} className="box gold" style={pos(b)}>
          <button
            type="button"
            title="Remove box"
            onClick={() => onChange(boxes.filter((_, j) => j !== i))}
          >
            ×
          </button>
        </div>
      ))}
      {draft && <div className="box draft" style={pos(draft)} />}
    </div>
  );
}

const pos = ([x0, y0, x1, y1]: Box) => ({
  left: `${x0 * 100}%`,
  top: `${y0 * 100}%`,
  width: `${(x1 - x0) * 100}%`,
  height: `${(y1 - y0) * 100}%`,
});
