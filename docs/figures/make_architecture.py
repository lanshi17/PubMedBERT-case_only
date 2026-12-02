#!/usr/bin/env python3
"""Generate the variant_case-dora architecture figure as draw.io XML.

The layout is a single bottom-to-top path: input -> chunks -> frozen PubMedBERT
with DoRA adapters -> chunk vectors -> two pooling branches -> concat -> two
heads -> per-head decisions.

    python3 docs/figures/make_architecture.py
"""

from __future__ import annotations

import html
from pathlib import Path

OUT = Path(__file__).resolve().parent / "variant_case_architecture.drawio"

W, H = 940, 1060
CX = 470


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def style(fill: str, *, bold: bool = False, stroke: str = "#1a1a1a", width: float = 2.0, dashed: bool = False) -> str:
    parts = [
        "rounded=1",
        "arcSize=8",
        "whiteSpace=wrap",
        "html=1",
        f"fillColor={fill}",
        f"strokeColor={stroke}",
        f"strokeWidth={width}",
        "fontSize=15",
        f"fontStyle={1 if bold else 0}",
        "fontColor=#1a1a1a",
        "fontFamily=Helvetica, Arial, sans-serif",
        "align=center",
        "verticalAlign=middle",
    ]
    if dashed:
        parts.extend(["dashed=1", "dashPattern=4 4"])
    return ";".join(parts) + ";"


TEXT = ";".join(
    [
        "text",
        "html=1",
        "strokeColor=none",
        "fillColor=none",
        "align=center",
        "verticalAlign=middle",
        "whiteSpace=wrap",
        "fontColor=#1a1a1a",
        "fontFamily=Helvetica, Arial, sans-serif",
    ]
)

EDGE = ";".join(
    [
        "edgeStyle=none",
        "html=1",
        "endArrow=block",
        "endFill=1",
        "endSize=6",
        "strokeColor=#1a1a1a",
        "strokeWidth=1.6",
        "rounded=0",
    ]
) + ";"

cells: list[str] = []


def box(
    cid: str,
    x: int,
    y: int,
    w: int,
    h: int,
    text: str,
    fill: str,
    *,
    bold: bool = False,
    size: int | None = None,
    width: float = 2.0,
    dashed: bool = False,
    valign: str = "middle",
    stroke: str = "#1a1a1a",
) -> None:
    st = style(fill, bold=bold, stroke=stroke, width=width, dashed=dashed)
    if valign != "middle":
        st = st.replace("verticalAlign=middle", f"verticalAlign={valign};spacingTop=10")
    if size is not None:
        st = st.replace("fontSize=15", f"fontSize={size}")
    cells.append(
        f'<mxCell id="{cid}" value="{esc(text).replace(chr(10), "&lt;br&gt;")}" '
        f'style="{st}" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" /></mxCell>'
    )


def label(
    cid: str,
    x: int,
    y: int,
    w: int,
    h: int,
    text: str,
    *,
    size: int = 14,
    bold: bool = False,
    align: str = "center",
) -> None:
    st = TEXT + f";fontSize={size};fontStyle={1 if bold else 0};align={align};"
    cells.append(
        f'<mxCell id="{cid}" value="{esc(text).replace(chr(10), "&lt;br&gt;")}" '
        f'style="{st}" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" /></mxCell>'
    )


def edge(cid: str, points: list[tuple[int, int]], *, arrow: bool = True, width: float = 1.6) -> None:
    st = EDGE.replace("strokeWidth=1.6", f"strokeWidth={width}")
    if not arrow:
        st = st.replace("endArrow=block", "endArrow=none")
    (x0, y0), *rest = points
    head = (
        f'<mxPoint x="{x0}" y="{y0}" as="sourcePoint" />'
        f'<mxPoint x="{rest[-1][0]}" y="{rest[-1][1]}" as="targetPoint" />'
    )
    if len(rest) > 1:
        waypoints = "".join(f'<mxPoint x="{x}" y="{y}" />' for x, y in rest[:-1])
        head += f'<Array as="points">{waypoints}</Array>'
    cells.append(
        f'<mxCell id="{cid}" value="" style="{st}" edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry">{head}</mxGeometry></mxCell>'
    )


# --- main path ---------------------------------------------------------------
box("input", CX - 200, 960, 400, 52, "Title · Abstract · Full text", "#F7DEDE")
box(
    "chunks",
    CX - 200,
    860,
    400,
    78,
    "Tokenize · 480-token chunks\n≤ 12 chunks · keep first 2\nrest evenly spaced",
    "#F7DEDE",
)

box("enc_bg", 230, 580, 480, 250, "", "#E8E4F4", stroke="none", width=0)
frame = [(230, 580), (710, 580), (710, 830), (230, 830), (230, 580)]
for index in range(len(frame) - 1):
    edge(f"enc_frame_{index}", [frame[index], frame[index + 1]], arrow=False, width=2.0)
label("enc_title", 246, 592, 448, 24, "PubMedBERT encoder · frozen", size=15, bold=True)
box("ffn", 270, 630, 400, 48, "Feed-forward · GELU", "#CDEBF5", size=14)
box("attn", 270, 710, 400, 48, "Multi-head self-attention", "#FCE2C4", size=14)
label("repeat", 672, 684, 36, 22, "× 12", size=14, bold=True)

box(
    "chunk_vec",
    250,
    480,
    440,
    60,
    "Chunk vectors · n × 768\nmasked mean of tokens",
    "#E8E4F4",
)

box("pool_all", 150, 380, 210, 70, "L2-normalized mean\nover all n chunks", "#CDEBF5")
box("pool_head", 580, 380, 210, 70, "L2-normalized mean\nover the first 2 chunks", "#CDEBF5")
box("concat", CX - 180, 290, 360, 50, "Concatenate · 1536-d", "#CDEBF5")

box("head_case", 130, 155, 230, 105, "case head\nLinear 1536 → 2\nsoftmax → p(case)\ntemperature T = 0.35", "#D5EED8", size=14)
box("head_variant", 610, 155, 230, 105, "variant head\nLinear 1536 → 2\nsoftmax → p(variant)\ntemperature T = 0.30", "#D5EED8", size=14)

label("dec_case", 115, 70, 260, 50, "case if p ≥ 0.877\nreview band ±0.05", size=14)
label("dec_variant", 595, 70, 260, 50, "variant if p ≥ 0.687\nreview band ±0.10", size=14)

# --- DoRA annotation ---------------------------------------------------------
box(
    "dora",
    725,
    640,
    205,
    130,
    "DoRA adapter · trained\nr = 16 · α = 32\nquery, value\n614,404 trainable\n0.56 % of 110M",
    "#F3F0C6",
    size=13,
    width=1.6,
)
edge("dora_leader", [(711, 705), (723, 705)], arrow=False, width=1.2)

# --- arrows ------------------------------------------------------------------
edge("e_input_chunks", [(CX, 959), (CX, 939)])
edge("e_chunks_enc", [(CX, 859), (CX, 759)])
edge("e_attn_ffn", [(CX, 709), (CX, 679)])
edge("e_ffn_out", [(CX, 629), (CX, 541)])

edge("e_vec_pool", [(CX, 479), (CX, 464), (255, 464), (255, 451)])
edge("e_vec_pool2", [(CX, 464), (685, 464), (685, 451)])

edge("e_pool_stem1", [(255, 379), (255, 359)], arrow=False)
edge("e_pool_bus", [(255, 358), (685, 358)], arrow=False)
edge("e_pool_stem2", [(685, 379), (685, 359)], arrow=False)
edge("e_pool_concat", [(CX, 358), (CX, 341)])

edge("e_concat_heads", [(CX, 289), (CX, 274), (245, 274), (245, 261)])
edge("e_concat_heads2", [(470, 274), (725, 274), (725, 261)])

edge("e_case_dec", [(245, 154), (245, 121)])
edge("e_variant_dec", [(725, 154), (725, 121)])

xml = (
    '<mxfile host="app.diagrams.net" agent="omp" version="24.7.17" pages="1">\n'
    '  <diagram id="variant-case-dora" name="architecture">\n'
    f'    <mxGraphModel dx="{W}" dy="{H}" grid="0" gridSize="10" guides="1" tooltips="1" '
    'connect="1" arrows="1" fold="1" page="1" pageScale="1" '
    f'pageWidth="{W}" pageHeight="{H}" math="0" shadow="0">\n'
    "      <root>\n        <mxCell id=\"0\" /><mxCell id=\"1\" parent=\"0\" />\n"
    + "\n".join("        " + cell for cell in cells)
    + "\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n"
)
OUT.write_text(xml, encoding="utf-8")
print(f"wrote {OUT} ({len(cells)} cells)")
