"""Generate the `tiny_mm` fixture dataset (contract v1) and its defect variants.

    uv run python -m mmrag.fixtures.generate_tiny_mm

Three synthetic documents x 10 pages (tables, a technical manual with diagrams, bar charts),
12 queries, and qrels with grades, normalized bounding boxes, page-level gold, and one char span.
Each drawn block records its exact pixel box and its char span in the page's canonical text,
so ground truth is exact. Chart values are drawn as bar heights only (no value labels), so
chart queries need the image, not the text.

Text, qrels, and queries are fully deterministic. Rendered pixels can differ slightly across
Pillow versions, so the committed Parquet files are the source of truth for tests.
"""

from __future__ import annotations

import io
import json
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

W, H = 850, 1100
MARGIN = 60
FONT_SIZE = 17
LINE_H = 24
SEED = 20261119

HERE = Path(__file__).resolve().parent
OUT = HERE / "tiny_mm"
DEFECTS_OUT = HERE / "tiny_mm_defects"


def _font(size: int = FONT_SIZE) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


@dataclass
class Block:
    key: str
    bbox_px: tuple[int, int, int, int]
    char_start: int
    char_end: int


@dataclass
class Page:
    doc_id: str
    page_no: int
    header: str
    img: Image.Image = field(init=False)
    draw: ImageDraw.ImageDraw = field(init=False)
    parts: list[str] = field(default_factory=list)
    blocks: dict[str, Block] = field(default_factory=dict)
    y: int = MARGIN

    def __post_init__(self) -> None:
        self.img = Image.new("RGB", (W, H), "white")
        self.draw = ImageDraw.Draw(self.img)
        self._text_line(self.header, size=13, fill="#666666", record=True)
        self.draw.line([(MARGIN, self.y), (W - MARGIN, self.y)], fill="#999999", width=1)
        self.y += 18

    # -- canonical text bookkeeping
    @property
    def text(self) -> str:
        return "\n".join(self.parts)

    def _append_text(self, chunk: str) -> tuple[int, int]:
        start = len(self.text) + (1 if self.parts else 0)
        self.parts.append(chunk)
        return start, start + len(chunk)

    def _text_line(
        self, s: str, *, size: int = FONT_SIZE, fill: str = "black", record: bool = False
    ) -> None:
        self.draw.text((MARGIN, self.y), s, font=_font(size), fill=fill)
        if record:
            self._append_text(s)
        self.y += int(size * 1.45)

    def _wrap(self, text: str, width: int) -> list[str]:
        font = _font()
        lines: list[str] = []
        line = ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if font.getlength(trial) <= width:
                line = trial
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        return lines

    # -- blocks
    def heading(self, s: str, key: str | None = None) -> None:
        top = self.y
        self.draw.text((MARGIN, self.y), s, font=_font(24), fill="black")
        start, end = self._append_text(s)
        self.y += 40
        if key:
            self.blocks[key] = Block(key, (MARGIN - 4, top - 4, W - MARGIN, self.y - 6), start, end)

    def paragraph(self, s: str, key: str | None = None) -> None:
        top = self.y
        lines = self._wrap(s, W - 2 * MARGIN)
        for ln in lines:
            self.draw.text((MARGIN, self.y), ln, font=_font(), fill="black")
            self.y += LINE_H
        start, end = self._append_text(s)
        self.y += 12
        if key:
            self.blocks[key] = Block(key, (MARGIN - 4, top - 4, W - MARGIN, self.y - 8), start, end)

    def table(self, rows: list[list[str]], key: str | None = None) -> None:
        top = self.y
        ncol = len(rows[0])
        col_w = (W - 2 * MARGIN) // ncol
        row_h = 32
        for r, row in enumerate(rows):
            y0 = self.y + r * row_h
            if r == 0:
                self.draw.rectangle([MARGIN, y0, W - MARGIN, y0 + row_h], fill="#e8eef7")
            for c, cell in enumerate(row):
                self.draw.text((MARGIN + c * col_w + 8, y0 + 7), cell, font=_font(15), fill="black")
        bottom = self.y + len(rows) * row_h
        for r in range(len(rows) + 1):
            yy = self.y + r * row_h
            self.draw.line([(MARGIN, yy), (W - MARGIN, yy)], fill="#555555", width=1)
        for c in range(ncol + 1):
            xx = MARGIN + c * col_w if c < ncol else W - MARGIN
            self.draw.line([(xx, self.y), (xx, bottom)], fill="#555555", width=1)
        start, end = self._append_text("\n".join(" | ".join(row) for row in rows))
        self.y = bottom + 20
        if key:
            self.blocks[key] = Block(
                key, (MARGIN - 2, top - 2, W - MARGIN + 2, bottom + 2), start, end
            )

    def bar_chart(
        self, title: str, cats: list[str], values: list[float], axis: str, key: str | None = None
    ) -> None:
        top = self.y
        self.draw.text((MARGIN, self.y), title, font=_font(18), fill="black")
        self.y += 34
        x0, y0, x1, y1 = MARGIN + 50, self.y, W - MARGIN, self.y + 300
        self.draw.line([(x0, y0), (x0, y1), (x1, y1)], fill="black", width=2)
        self.draw.text((x0 + 8, y0), axis, font=_font(13), fill="#333333")
        vmax = max(values) * 1.15
        slot = (x1 - x0) / len(cats)
        for i, (cat, val) in enumerate(zip(cats, values, strict=True)):
            bx0 = x0 + i * slot + slot * 0.2
            bx1 = x0 + (i + 1) * slot - slot * 0.2
            by0 = y1 - (val / vmax) * (y1 - y0)
            self.draw.rectangle([bx0, by0, bx1, y1], fill="#4a78b5")
            self.draw.text((bx0, y1 + 8), cat, font=_font(14), fill="black")
        bottom = y1 + 36
        start, end = self._append_text("\n".join([title, axis, *cats]))
        self.y = bottom + 16
        if key:
            self.blocks[key] = Block(key, (MARGIN - 4, top - 4, W - MARGIN + 4, bottom), start, end)

    def diagram(self, labels: list[str], key: str | None = None) -> None:
        """Left-to-right flow of labeled boxes joined by arrows."""
        top = self.y
        n = len(labels)
        box_w, box_h, gap = 140, 70, (W - 2 * MARGIN - len(labels) * 140) // max(1, n - 1)
        cy = self.y + 60
        for i, lab in enumerate(labels):
            bx = MARGIN + i * (box_w + gap)
            self.draw.rectangle(
                [bx, cy - box_h // 2, bx + box_w, cy + box_h // 2], outline="black", width=2
            )
            for j, part in enumerate(lab.split(" ", 1)):
                self.draw.text((bx + 10, cy - 22 + j * 22), part, font=_font(15), fill="black")
            if i < n - 1:
                ax0, ax1 = bx + box_w + 4, bx + box_w + gap - 4
                self.draw.line([(ax0, cy), (ax1, cy)], fill="black", width=2)
                self.draw.polygon([(ax1, cy), (ax1 - 10, cy - 6), (ax1 - 10, cy + 6)], fill="black")
        bottom = cy + box_h // 2 + 20
        start, end = self._append_text(" -> ".join(labels))
        self.y = bottom + 16
        if key:
            self.blocks[key] = Block(key, (MARGIN - 4, top, W - MARGIN + 4, bottom), start, end)

    def png(self) -> bytes:
        buf = io.BytesIO()
        self.img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def _money(v: float) -> str:
    return f"${v:,.1f}M"


def build() -> tuple[list[Page], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(SEED)
    pages: list[Page] = []

    def new(doc: str, n: int, header: str) -> Page:
        p = Page(doc, n, f"{header} - page {n}")
        pages.append(p)
        return p

    # ---------------------------------------------------------------- Doc A: finance
    A, ah = "northwind_annual_report_2025", "Northwind Holdings Annual Report 2025"
    segs = ["Marine", "Logistics", "Energy", "Retail"]
    rev25 = [round(rng.uniform(120, 480), 1) for _ in segs]
    rev24 = [round(v * rng.uniform(0.8, 0.97), 1) for v in rev25]
    regions = ["North", "South", "East", "West"]
    reg_rev = [round(rng.uniform(150, 420), 1) for _ in regions]
    headcount = rng.randint(4200, 6800)
    dividend = round(rng.uniform(0.45, 0.95), 2)

    p = new(A, 1, ah)
    p.heading("Northwind Holdings 2025 Annual Report")
    p.paragraph(
        "Northwind Holdings is a diversified operator of marine, logistics, energy and retail "
        "businesses. This report covers the fiscal year ended December 31, 2025."
    )
    p = new(A, 2, ah)
    p.heading("Letter to Shareholders")
    p.paragraph(
        "The year brought record volumes across our logistics network and a disciplined "
        "approach to capital allocation. We continued to invest in fleet renewal while "
        "returning capital to shareholders."
    )
    p = new(A, 3, ah)
    p.heading("Revenue by Segment, 2025")
    p.table(
        [["Segment", "Revenue 2025", "Share"]]
        + [[s, _money(v), f"{v / sum(rev25):.0%}"] for s, v in zip(segs, rev25, strict=True)],
        key="a_rev25",
    )
    p = new(A, 4, ah)
    p.heading("Revenue by Segment, 2024")
    p.table(
        [["Segment", "Revenue 2024", "Share"]]
        + [[s, _money(v), f"{v / sum(rev24):.0%}"] for s, v in zip(segs, rev24, strict=True)]
    )
    p = new(A, 5, ah)
    p.heading("Operating Costs")
    p.table(
        [
            ["Category", "2025", "2024"],
            ["Fuel", _money(rng.uniform(60, 90)), _money(rng.uniform(55, 85))],
            ["Labor", _money(rng.uniform(150, 220)), _money(rng.uniform(140, 210))],
            ["Maintenance", _money(rng.uniform(30, 60)), _money(rng.uniform(28, 58))],
        ]
    )
    p = new(A, 6, ah)
    p.heading("Capital Returns")
    p.paragraph("We increased our investment in renewal programs during the year.")
    p.paragraph(
        f"The Board declared a quarterly dividend of ${dividend:.2f} per share, payable in "
        "each quarter of the coming fiscal year, subject to Board approval.",
        key="a_div",
    )
    p = new(A, 7, ah)
    p.heading("Revenue by Region")
    p.bar_chart("Revenue by region, 2025", regions, reg_rev, "USD millions", key="a_region_chart")
    p = new(A, 8, ah)
    p.heading("Workforce")
    p.table(
        [
            ["Metric", "2025", "2024"],
            ["Employees at year end", f"{headcount:,}", f"{headcount - rng.randint(150, 400):,}"],
            ["Safety incident rate", "0.42", "0.51"],
        ],
        key="a_headcount",
    )
    p = new(A, 9, ah)
    p.heading("Principal Risks")
    p.paragraph(
        "Our results are exposed to fuel price volatility, labor availability, regulatory "
        "change in shipping lanes, and demand cycles in retail."
    )
    p = new(A, 10, ah)
    p.heading("Outlook")
    p.paragraph("For 2026 we expect moderate growth in logistics and stable marine volumes.")

    # ---------------------------------------------------------------- Doc B: technical manual
    B, bh = "pump_service_manual_p200", "P200 Centrifugal Pump Service Manual"
    torque = rng.choice([35, 40, 45, 50])
    seal_interval = rng.choice([500, 750, 1000])
    p = new(B, 1, bh)
    p.heading("P200 Service Manual: Safety")
    p.paragraph(
        "Before servicing the pump, isolate electrical power, apply lockout tags, close the "
        "inlet and outlet valves, and drain the casing.",
        key="b_safety",
    )
    p = new(B, 2, bh)
    p.heading("Parts List")
    p.table(
        [
            ["Part no.", "Description", "Qty"],
            ["P200-11", "Impeller", "1"],
            ["P200-14", "Mechanical seal", "1"],
            ["P200-20", "Housing gasket", "2"],
        ]
    )
    p = new(B, 3, bh)
    p.heading("Hydraulic Flow Path")
    p.diagram(
        ["Inlet valve", "Strainer basket", "Impeller housing", "Discharge valve"],
        key="b_flow_diagram",
    )
    p = new(B, 4, bh)
    p.heading("Procedure: Impeller Removal")
    p.paragraph(
        "1. Remove the eight casing bolts. 2. Withdraw the back pull-out assembly. "
        "3. Unscrew the impeller nut counterclockwise. 4. Pull the impeller from the shaft."
    )
    p = new(B, 5, bh)
    p.heading("Torque Specifications")
    p.table(
        [
            ["Fastener", "Torque (N m)"],
            ["Impeller bolts", str(torque)],
            ["Casing bolts", str(torque + 30)],
            ["Motor mount bolts", str(torque + 55)],
        ],
        key="b_torque",
    )
    p = new(B, 6, bh)
    p.heading("Troubleshooting")
    p.table(
        [
            ["Symptom", "Check"],
            ["Excessive vibration", "Impeller balance and bearings"],
            ["Low flow", "Strainer basket blockage"],
            ["Seal leak", "Seal faces and spring"],
        ],
        key="b_trouble",
    )
    p = new(B, 7, bh)
    p.heading("Procedure: Seal Replacement")
    p.paragraph(
        "Remove the impeller first, then slide the mechanical seal from the shaft sleeve. "
        "Lubricate the new seal faces with clean water only."
    )
    p = new(B, 8, bh)
    p.heading("Electrical Supply")
    p.diagram(["Supply panel", "Motor starter", "Overload relay", "Pump motor"])
    p = new(B, 9, bh)
    p.heading("Maintenance Schedule")
    p.table(
        [
            ["Task", "Interval (hours)"],
            ["Inspect mechanical seal", str(seal_interval)],
            ["Grease bearings", "2000"],
            ["Replace housing gasket", "4000"],
        ],
        key="b_schedule",
    )
    p = new(B, 10, bh)
    p.heading("Warranty")
    p.paragraph("The P200 is warranted for 24 months from installation when serviced per schedule.")

    # ---------------------------------------------------------------- Doc C: research brief
    C, ch = "solar_adoption_brief_2025", "Residential Solar Adoption Brief 2025"
    regs = ["Coastal", "Plains", "Mountain", "Desert"]
    adopt25 = [round(rng.uniform(8, 30), 1) for _ in regs]
    adopt24 = [round(v * rng.uniform(0.6, 0.9), 1) for v in adopt25]
    cost_kw = {
        "Residential": rng.randint(2600, 3200),
        "Commercial": rng.randint(1700, 2300),
        "Utility": rng.randint(900, 1300),
    }
    rebates = {
        "Home Energy Credit": rng.randint(1500, 3000),
        "Battery Bonus": rng.randint(3100, 4500),
        "Rural Solar Grant": rng.randint(800, 1400),
    }
    p = new(C, 1, ch)
    p.heading("Residential Solar Adoption 2025")
    p.paragraph(
        "This brief summarizes household solar adoption by region and the cost and policy "
        "factors that shaped it."
    )
    p = new(C, 2, ch)
    p.heading("Adoption by Region, 2025")
    p.bar_chart(
        "Share of households with rooftop solar, 2025",
        regs,
        adopt25,
        "percent",
        key="c_adopt25_chart",
    )
    p = new(C, 3, ch)
    p.heading("Adoption by Region, 2024")
    p.bar_chart("Share of households with rooftop solar, 2024", regs, adopt24, "percent")
    p = new(C, 4, ch)
    p.heading("Methods")
    p.paragraph(
        "Adoption shares come from utility interconnection records matched to household counts."
    )
    p = new(C, 5, ch)
    p.heading("Installed Cost")
    p.table(
        [["Segment", "Average cost per kW"]] + [[k, f"${v:,}"] for k, v in cost_kw.items()],
        key="c_cost",
    )
    p = new(C, 6, ch)
    p.heading("Installations by Sector")
    p.bar_chart(
        "New installations by sector, 2025",
        ["Homes", "Farms", "Schools", "Shops"],
        [round(rng.uniform(5, 40), 1) for _ in range(4)],
        "thousands",
    )
    p = new(C, 7, ch)
    p.heading("Policy Context")
    p.paragraph("State incentive programs expanded in 2025, with new support for battery storage.")
    p = new(C, 8, ch)
    p.heading("Incentive Programs")
    p.table([["Program", "Rebate"]] + [[k, f"${v:,}"] for k, v in rebates.items()], key="c_rebates")
    p = new(C, 9, ch)
    p.heading("Conclusions")
    p.paragraph("Adoption grew in every region; storage incentives are the main lever for 2026.")
    p = new(C, 10, ch)
    p.heading("References")
    p.paragraph("Utility interconnection filings; state energy office program reports.")

    # ---------------------------------------------------------------- Queries + qrels
    best_region = regions[reg_rev.index(max(reg_rev))]
    best_adopt = regs[adopt25.index(max(adopt25))]
    best_rebate = max(rebates, key=lambda k: rebates[k])
    marine = rev25[segs.index("Marine")]

    def pg(doc: str, n: int) -> Page:
        return next(x for x in pages if x.doc_id == doc and x.page_no == n)

    queries: list[dict[str, Any]] = []
    qrels: list[dict[str, Any]] = []

    def q(
        qid: str,
        text: str,
        answer: str,
        tags: list[str],
        gold: list[tuple[str, int, int, str | None, str]],
    ) -> None:
        """gold entries: (doc, page_no, grade, block_key | None, mode) mode in box|span|page."""
        queries.append(
            {"query_id": qid, "text": text, "answer": answer, "tags": tags, "language": "en"}
        )
        for doc, n, grade, key, mode in gold:
            page = pg(doc, n)
            row: dict[str, Any] = {
                "query_id": qid,
                "corpus_id": f"{doc}-p{n:02d}",
                "score": grade,
                "bboxes": None,
                "char_start": None,
                "char_end": None,
            }
            if key is not None:
                b = page.blocks[key]
                if mode == "box":
                    x0, y0, x1, y1 = b.bbox_px
                    row["bboxes"] = [
                        [round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)]
                    ]
                elif mode == "span":
                    row["char_start"], row["char_end"] = b.char_start, b.char_end
            qrels.append(row)

    q(
        "q01",
        "What was Northwind's Marine segment revenue in 2025?",
        _money(marine),
        ["table"],
        [(A, 3, 2, "a_rev25", "box")],
    )
    q(
        "q02",
        "How much is Northwind's quarterly dividend per share?",
        f"${dividend:.2f}",
        ["text"],
        [(A, 6, 2, "a_div", "span")],
    )
    q(
        "q03",
        "Which region generated the most revenue for Northwind in 2025?",
        best_region,
        ["chart", "visual"],
        [(A, 7, 2, "a_region_chart", "box")],
    )
    q(
        "q04",
        "How many employees did Northwind have at the end of 2025?",
        f"{headcount:,}",
        ["table"],
        [(A, 8, 2, "a_headcount", "box")],
    )
    q(
        "q05",
        "What torque should the P200 impeller bolts be tightened to?",
        f"{torque} N m",
        ["table"],
        [(B, 5, 2, "b_torque", "box")],
    )
    q(
        "q06",
        "Which component sits between the strainer basket and the discharge valve?",
        "Impeller housing",
        ["diagram", "visual"],
        [(B, 3, 2, "b_flow_diagram", "box")],
    )
    q(
        "q07",
        "What should be checked if the pump vibrates excessively?",
        "Impeller balance and bearings",
        ["table"],
        [(B, 6, 2, "b_trouble", "box")],
    )
    q(
        "q08",
        "How often should the mechanical seal be inspected?",
        f"Every {seal_interval} hours",
        ["table"],
        [(B, 9, 2, "b_schedule", "box")],
    )
    q(
        "q09",
        "Which region had the highest residential solar adoption in 2025?",
        best_adopt,
        ["chart", "visual"],
        [(C, 2, 2, "c_adopt25_chart", "box")],
    )
    q(
        "q10",
        "What is the average installed cost per kW for commercial solar?",
        f"${cost_kw['Commercial']:,}",
        ["table"],
        [(C, 5, 2, "c_cost", "box")],
    )
    q(
        "q11",
        "Which incentive program offers the largest rebate?",
        best_rebate,
        ["table"],
        [(C, 8, 2, "c_rebates", "box")],
    )
    q(
        "q12",
        "Before servicing the P200, what must be isolated, and what torque applies to the "
        "impeller bolts?",
        f"Electrical power; {torque} N m",
        ["multi_hop", "text", "table"],
        [(B, 1, 1, None, "page"), (B, 5, 2, "b_torque", "box")],
    )
    return pages, queries, qrels


# ---------------------------------------------------------------- Parquet writing

CORPUS_SCHEMA = pa.schema(
    [
        ("corpus_id", pa.string()),
        ("text", pa.string()),
        ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("doc_id", pa.string()),
        ("page_no", pa.int32()),
        ("title", pa.string()),
        ("metadata", pa.string()),
    ]
)
QUERIES_SCHEMA = pa.schema(
    [
        ("query_id", pa.string()),
        ("text", pa.string()),
        ("answer", pa.string()),
        ("tags", pa.list_(pa.string())),
        ("language", pa.string()),
    ]
)
QRELS_SCHEMA = pa.schema(
    [
        ("query_id", pa.string()),
        ("corpus_id", pa.string()),
        ("score", pa.int32()),
        ("bboxes", pa.list_(pa.list_(pa.float64()))),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
    ]
)

CARD = {
    "contract_version": 1,
    "license": "CC0-1.0",
    "work_type": "mixed",
    "modalities": ["text", "image"],
    "description": (
        "Synthetic 30-page multimodal fixture for mmrag tests (tables, charts, diagrams)."
    ),
}


def _write_card(out: Path, card: dict[str, Any] | None) -> None:
    lines = ["---", "license: cc0-1.0", "mmrag:"]
    for k, v in (card or {}).items():
        lines.append(f"  {k}: {json.dumps(v)}")
    if card is None:
        lines = ["---", "mmrag:", "  contract_version: 1"]
    lines += [
        "---",
        "",
        "# tiny_mm",
        "",
        "Synthetic fixture generated by `mmrag.fixtures.generate_tiny_mm`. Do not edit by hand.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def write_dataset(
    out: Path,
    corpus: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    qrels: list[dict[str, Any]],
    card: dict[str, Any] | None,
    *,
    drop_qrels_column: str | None = None,
) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(corpus, schema=CORPUS_SCHEMA), out / "corpus.parquet")
    pq.write_table(pa.Table.from_pylist(queries, schema=QUERIES_SCHEMA), out / "queries.parquet")
    qt = pa.Table.from_pylist(qrels, schema=QRELS_SCHEMA)
    if drop_qrels_column:
        qt = qt.drop_columns([drop_qrels_column])
    pq.write_table(qt, out / "qrels.parquet")
    _write_card(out, card)


def corpus_rows(pages: list[Page]) -> list[dict[str, Any]]:
    return [
        {
            "corpus_id": f"{p.doc_id}-p{p.page_no:02d}",
            "text": p.text,
            "image": {"bytes": p.png(), "path": f"{p.doc_id}-p{p.page_no:02d}.png"},
            "doc_id": p.doc_id,
            "page_no": p.page_no,
            "title": p.header.rsplit(" - page", 1)[0],
            "metadata": json.dumps({"blocks": sorted(p.blocks)}),
        }
        for p in pages
    ]


def write_defects(
    corpus: list[dict[str, Any]], queries: list[dict[str, Any]], qrels: list[dict[str, Any]]
) -> None:
    """One subdirectory per defect, built from a small valid subset."""
    if DEFECTS_OUT.exists():
        shutil.rmtree(DEFECTS_OUT)
    keep = {
        "northwind_annual_report_2025-p03",
        "northwind_annual_report_2025-p06",
        "northwind_annual_report_2025-p07",
    }
    c = [r for r in corpus if r["corpus_id"] in keep]
    qr = [r for r in qrels if r["corpus_id"] in keep]
    qids = {r["query_id"] for r in qr}
    qs = [r for r in queries if r["query_id"] in qids]

    def variant(name: str, **kw: Any) -> None:
        write_dataset(
            DEFECTS_OUT / name,
            kw.get("corpus", c),
            kw.get("queries", qs),
            kw.get("qrels", qr),
            kw.get("card", CARD),
            drop_qrels_column=kw.get("drop_qrels_column"),
        )

    variant("valid_subset")
    variant("duplicate_corpus_id", corpus=[*c, dict(c[0])])
    variant("dangling_qrel", qrels=[*qr, {**qr[0], "corpus_id": "does-not-exist"}])
    variant("bbox_out_of_range", qrels=[{**qr[0], "bboxes": [[0.1, 0.1, 1.4, 0.5]]}, *qr[1:]])
    variant(
        "undecodable_image",
        corpus=[{**c[0], "image": {"bytes": b"not an image", "path": "x.png"}}, *c[1:]],
    )
    variant("missing_license", card={k: v for k, v in CARD.items() if k != "license"})
    variant("missing_column", drop_qrels_column="score")


def main() -> None:
    pages, queries, qrels = build()
    corpus = corpus_rows(pages)
    write_dataset(OUT, corpus, queries, qrels, CARD)
    write_defects(corpus, queries, qrels)
    print(f"wrote {len(corpus)} pages, {len(queries)} queries, {len(qrels)} qrels -> {OUT}")


if __name__ == "__main__":
    main()
