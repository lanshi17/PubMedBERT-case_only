#!/usr/bin/env python3
"""Render the draw.io figure to SVG (single source of truth: the .drawio file).

The drawio desktop CLI is not installed in this environment, so this script maps
the subset of draw.io used by ``make_architecture.py`` (rounded boxes, text
cells, straight/orthogonal connectors with filled arrowheads) onto plain SVG.

    python3 docs/figures/render_svg.py
    inkscape docs/figures/variant_case_architecture.svg --export-type=pdf \
        --export-filename=docs/figures/variant_case_architecture.pdf
"""

from __future__ import annotations

import html
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "variant_case_architecture.drawio"
OUT = HERE / "variant_case_architecture.svg"


def parse_style(style: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in style.split(";"):
        if not part.strip():
            continue
        if "=" in part:
            key, value = part.split("=", 1)
            out[key.strip()] = value.strip()
        else:
            out[part.strip()] = "1"
    return out


def text_lines(value: str) -> list[str]:
    value = html.unescape(value)
    return [line for line in value.split("<br>")]


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def main() -> None:
    root = ET.fromstring(SRC.read_bytes())
    model = root.find(".//mxGraphModel")
    assert model is not None
    width = int(model.get("pageWidth", "1200"))
    height = int(model.get("pageHeight", "1400"))
    # 170 mm printed width: 1 drawing unit = 0.5126 pt, so body text (15 units)
    # lands at ~7.7 pt at final size.
    pt_per_unit = 170 / 25.4 * 72 / width
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width * pt_per_unit:.2f}pt" '
        f'height="{height * pt_per_unit:.2f}pt" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<g font-family="Liberation Sans, DejaVu Sans, Helvetica, Arial, sans-serif">',
    ]

    def geometry(cell: ET.Element) -> tuple[float, float, float, float] | None:
        geo = cell.find("mxGeometry")
        if geo is None or geo.get("x") is None:
            return None
        return tuple(float(geo.get(k, "0")) for k in ("x", "y", "width", "height"))  # type: ignore[return-value]

    def vertex(cell: ET.Element) -> None:
        st = parse_style(cell.get("style", ""))
        box = geometry(cell)
        if box is None:
            return
        x, y, w, h = box
        value = cell.get("value", "")
        fill = st.get("fillColor", "none")
        stroke = st.get("strokeColor", "none")
        stroke_width = float(st.get("strokeWidth", "1"))
        dashed = st.get("dashed") == "1"
        is_text = st.get("text") == "1" or (fill == "none" and stroke in {"none", ""})

        if not is_text:
            rx = 0.0
            if st.get("rounded") == "1":
                rx = min(w, h) * float(st.get("arcSize", "10")) / 100.0
            dash = ' stroke-dasharray="4 4"' if dashed else ""
            svg.append(
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx:.2f}" '
                f'fill="{fill if fill != "none" else "none"}" '
                f'stroke="{stroke if stroke != "none" else "none"}" '
                f'stroke-width="{stroke_width}"{dash}/>'
            )
            if not value:
                return

        lines = text_lines(value)
        size = float(st.get("fontSize", "15"))
        bold = st.get("fontStyle") == "1"
        line_height = size + 3
        block = len(lines) * line_height
        valign = st.get("verticalAlign", "middle")
        if valign == "top":
            top = y + 10
        else:
            top = y + (h - block) / 2
        anchor = "middle"
        cx = x + w / 2
        if st.get("align") == "left":
            anchor, cx = "start", x + 4
        for index, line in enumerate(lines):
            baseline = top + line_height * index + size * 0.85
            weight = ' font-weight="bold"' if bold else ""
            svg.append(
                f'<text x="{cx:.2f}" y="{baseline:.2f}" font-size="{size}" '
                f'text-anchor="{anchor}" fill="{st.get("fontColor", "#1a1a1a")}"{weight}>{esc(line)}</text>'
            )

    def edge(cell: ET.Element) -> None:
        st = parse_style(cell.get("style", ""))
        geo = cell.find("mxGeometry")
        if geo is None:
            return
        points = []
        for point in geo.iter("mxPoint"):
            kind = point.get("as")
            if kind in {"sourcePoint", "targetPoint"}:
                points.append((float(point.get("x", "0")), float(point.get("y", "0"))))
            else:
                continue
        # waypoints live inside Array as ordinary mxPoint children
        array = geo.find("Array")
        if array is not None:
            mid = [(float(p.get("x", "0")), float(p.get("y", "0"))) for p in array.iter("mxPoint")]
            ordered = [points[0], *mid, points[-1]] if points else mid
        else:
            ordered = points
        if len(ordered) < 2:
            return
        width = float(st.get("strokeWidth", "1.6"))
        color = st.get("strokeColor", "#1a1a1a")
        path = " ".join(f"{'M' if i == 0 else 'L'} {px:.2f} {py:.2f}" for i, (px, py) in enumerate(ordered))
        svg.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )
        if st.get("endArrow") == "block":
            (x1, y1), (x2, y2) = ordered[-2], ordered[-1]
            dx, dy = x2 - x1, y2 - y1
            length = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            ux, uy = dx / length, dy / length
            size = float(st.get("endSize", "6")) * 1.6
            bx, by = x2 - ux * size, y2 - uy * size
            nx, ny = -uy * size * 0.42, ux * size * 0.42
            if st.get("endFill") != "0":
                svg.append(
                    f'<polygon points="{x2:.2f},{y2:.2f} {bx + nx:.2f},{by + ny:.2f} '
                    f'{bx - nx:.2f},{by - ny:.2f}" fill="{color}"/>'
                )
            else:
                svg.append(
                    f'<polyline points="{bx + nx:.2f},{by + ny:.2f} {x2:.2f},{y2:.2f} '
                    f'{bx - nx:.2f},{by - ny:.2f}" fill="none" stroke="{color}" stroke-width="{width}"/>'
                )

    # background blocks first so they never cover their children
    for cell in model.iter("mxCell"):
        st = parse_style(cell.get("style", ""))
        if cell.get("vertex") == "1" and st.get("strokeColor") == "none" and st.get("fillColor", "none") != "none":
            vertex(cell)
    for cell in model.iter("mxCell"):
        if cell.get("vertex") == "1":
            st = parse_style(cell.get("style", ""))
            if st.get("strokeColor") == "none" and st.get("fillColor", "none") != "none":
                continue
            vertex(cell)
    for cell in model.iter("mxCell"):
        if cell.get("edge") == "1":
            edge(cell)

    svg.append("</g>")
    svg.append("</svg>")
    OUT.write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
