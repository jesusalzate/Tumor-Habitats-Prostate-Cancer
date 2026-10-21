#!/usr/bin/env python3
"""Figure 1 (cohort flow + analysis pipeline) as an editable draw.io file and a PNG.

One layout definition is written twice: as draw.io XML (open and edit it in
diagrams.net) and as SVG, which Inkscape renders to PNG for the report. Small
MRI and habitat thumbnails from one development case are embedded as images.
"""

from __future__ import annotations

import argparse
import base64
import html
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.colors import ListedColormap

try:
    from .build_phase5_feature_panels import resolve_project_path
except ImportError:
    from build_phase5_feature_panels import resolve_project_path


V1 = "artifacts/habitats/prostate_mri_habitats_v1/"
V3 = "artifacts/habitats/prostate_mri_habitats_v1_3/"
THUMB_CASE = "picai__10021__1000021"
HABITAT_COLORS = ["#D55E00", "#0072B2", "#009E73"]  # Okabe-Ito
FONT = "Helvetica, Arial, sans-serif"

PURPLE = ("#EEEDFE", "#534AB7", "#26215C")
AMBER = ("#FAEEDA", "#854F0B", "#412402")
TEAL = ("#E1F5EE", "#0F6E56", "#04342C")
GRAY = ("#F1EFE8", "#888780", "#2C2C2A")
WHITE = ("#FFFFFF", "#B4B2A9", "#2C2C2A")


# ---------------------------------------------------------------- thumbnails
def thumbnails(folder: Path) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    case_dir = resolve_project_path(V1 + "phase3_registration/cases") / THUMB_CASE
    read = lambda name: sitk.GetArrayFromImage(sitk.ReadImage(str(case_dir / name))).astype(np.float32)
    images = {m: read(f"{m}_common.nii.gz") for m in ("t2w", "adc", "hbv")}
    gland = read("whole_gland_mask_common.nii.gz") > 0
    with h5py.File(resolve_project_path(V3 + "phase7_habitat_maps/habitat_maps.h5"), "r") as maps:
        lesion = maps["cases"][THUMB_CASE]["lesions"]["L001"]
        index = np.asarray(lesion["index_zyx"], dtype=np.int64)
        labels = np.asarray(lesion["panels/panel_a/raw_labels"])
        uncertainty = np.asarray(lesion["panels/panel_a/uncertainty"])
    mask = np.zeros(gland.shape, dtype=bool)
    mask[tuple(index.T)] = True
    lab = np.zeros(gland.shape, dtype=np.uint8)
    lab[tuple(index.T)] = labels
    unc = np.full(gland.shape, np.nan, dtype=np.float32)
    unc[tuple(index.T)] = uncertainty
    z = int(np.bincount(index[:, 0]).argmax())
    rows, cols = np.nonzero(gland[z] | mask[z])
    cy, cx = int((rows.min() + rows.max()) / 2), int((cols.min() + cols.max()) / 2)
    half = int(max(rows.max() - rows.min(), cols.max() - cols.min()) / 2) + 6
    crop = (z, slice(max(cy - half, 0), cy + half), slice(max(cx - half, 0), cx + half))
    paths = {}

    def save(name, draw):
        fig = plt.figure(figsize=(2, 2), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        draw(ax)
        out = folder / f"{name}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        paths[name] = out

    def window(m):
        return np.percentile(images[m][z][gland[z]], [1, 99])

    for m in ("t2w", "adc", "hbv"):
        lo, hi = window(m)
        save(m, lambda ax, m=m, lo=lo, hi=hi: (
            ax.imshow(images[m][crop], cmap="gray", vmin=lo, vmax=hi),
            ax.contour(mask[crop], levels=[0.5], colors="#EF9F27", linewidths=1.6)))
    lo, hi = window("t2w")
    save("habitats", lambda ax: (
        ax.imshow(images["t2w"][crop], cmap="gray", vmin=lo, vmax=hi),
        ax.imshow(np.ma.masked_equal(lab[crop], 0), cmap=ListedColormap(HABITAT_COLORS),
                  vmin=1, vmax=3, interpolation="nearest")))
    save("uncertainty", lambda ax: (
        ax.imshow(images["t2w"][crop], cmap="gray", vmin=lo, vmax=hi),
        ax.imshow(np.ma.masked_invalid(unc[crop]), cmap="magma", vmin=0, vmax=1, interpolation="nearest")))

    with h5py.File(resolve_project_path(V3 + "phase6_habitat_discovery/habitat_models.h5"), "r") as models:
        centroids = np.asarray(models["panels/panel_a/centroids_original_features"])
    fig, ax = plt.subplots(figsize=(2.6, 1.6), dpi=150)
    for h in range(3):
        ax.bar(np.arange(3) + (h - 1) * 0.26, centroids[h], 0.26, color=HABITAT_COLORS[h])
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xticks(range(3), ["T2W", "ADC", "HBV"], fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    out = folder / "centroids.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    paths["centroids"] = out
    return paths


# ---------------------------------------------------------------- layout
def layout(t: dict[str, Path]) -> tuple[list[dict], int, int]:
    E: list[dict] = []

    def box(x, y, w, h, color, lines, rx=10, sw=1.2, dashed=False):
        E.append(dict(kind="box", x=x, y=y, w=w, h=h, fill=color[0], stroke=color[1], ink=color[2],
                      lines=lines, rx=rx, sw=sw, dashed=dashed))

    def text(x, y, w, h, lines, anchor="middle"):
        E.append(dict(kind="text", x=x, y=y, w=w, h=h, lines=lines, anchor=anchor))

    def image(x, y, w, h, key):
        E.append(dict(kind="image", x=x, y=y, w=w, h=h, path=t[key]))

    def arrow(points, color="#5F5E5A"):
        E.append(dict(kind="edge", points=points, color=color, dashed=False))

    T = lambda s, size=14: (s, True, size)
    S = lambda s, size=12: (s, False, size)

    text(20, 14, 400, 28, [T("a   Study cohort", 17)], anchor="start")
    text(640, 14, 600, 28, [T("b   From bpMRI to a habitat phenotype", 17)], anchor="start")

    # ---- cohort flow
    mx, mw, mh = 30, 340, 62
    sx, sw_ = 400, 200
    ys = [56, 166, 276, 386, 496, 606, 716]
    main = [
        [T("PI-CAI public dataset"), S("1,500 bpMRI examinations · 3 centres")],
        [T("csPCa with expert lesion contour"), S("425 patients")],
        [T("Development cohort"), S("340 patients")],
        [T("Lesion covered by all sequences"), S("339 patients")],
        [T("Main analysis"), S("287 patients · 131 ISUP ≥3 · 156 ISUP 2")],
        [T("High-quality contours"), S("226 patients · sensitivity analysis")],
        [T("Lesion-level grade available"), S("134 patients · sensitivity analysis")],
    ]
    colors = [PURPLE] * 5 + [TEAL, TEAL]
    for y, lines, c in zip(ys, main, colors):
        box(mx, y, mw, mh, c, lines)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow([(mx + mw / 2, y0 + mh), (mx + mw / 2, y1)])
    side = [
        (0, GRAY, [T("Excluded", 12), S("1,075 without csPCa", 11)]),
        (1, AMBER, [T("Held-out test cohort", 12), S("85 patients · kept untouched", 11)]),
        (2, GRAY, [T("Excluded", 12), S("1: lesion outside DWI field", 11)]),
        (3, GRAY, [T("Excluded", 12), S("52: sequences misaligned", 11), S("on visual review", 11)]),
        (4, GRAY, [T("Excluded", 12), S("61: contour poorly matched to", 11), S("diffusion lesion, or < 0.2 mL", 11)]),
    ]
    for i, color, lines in side:
        ymid = ys[i] + mh + (ys[i + 1] - ys[i] - mh) / 2
        h = 50 if len(lines) == 2 else 62
        box(sx, ymid - h / 2, sw_, h, color, lines, rx=8, sw=1.0)
        arrow([(mx + mw / 2, ymid), (sx, ymid)], color="#888780")
    box(mx, 826, mw + sw_ + 30, 58, TEAL,
        [T("External cohort: Prostate158"), S("101 patients · habitat model applied unchanged to test transferability")])

    # ---- habitat pipeline (4 stages)
    px = [640, 910, 1180, 1450]
    pw, top, ph = 240, 56, 330
    box(px[0], top, pw, ph, WHITE, [])
    text(px[0], top + 10, pw, 22, [T("1   Biparametric MRI")])
    text(px[0], top + 34, pw, 18, [S("Expert contour of the index lesion", 11.5)])
    for k, m in enumerate(("t2w", "adc", "hbv")):
        image(px[0] + 12 + k * 74, top + 70, 68, 68, m)
        text(px[0] + 12 + k * 74, top + 142, 68, 16, [S(m.upper(), 11)])
    text(px[0] + 10, top + 180, pw - 20, 130, [S("T2-weighted, ADC and", 11.5), S("high-b-value images", 11.5),
                                                S("aligned voxel by voxel", 11.5)])
    box(px[1], top, pw, ph, WHITE, [])
    text(px[1], top + 10, pw, 22, [T("2   Shared habitat model")])
    image(px[1] + 25, top + 50, 190, 117, "centroids")
    text(px[1] + 10, top + 180, pw - 20, 130, [S("Three habitats learnt once", 11.5), S("from all development lesions,", 11.5),
                                                S("identical for every patient", 11.5), S("(no outcome data used)", 11.5)])
    box(px[2], top, pw, ph, WHITE, [])
    text(px[2], top + 10, pw, 22, [T("3   Habitat map")])
    image(px[2] + 14, top + 52, 102, 102, "habitats")
    image(px[2] + 124, top + 52, 102, 102, "uncertainty")
    text(px[2] + 14, top + 158, 102, 16, [S("Habitats", 11)])
    text(px[2] + 124, top + 158, 102, 16, [S("Uncertainty", 11)])
    text(px[2] + 10, top + 196, pw - 20, 110, [S("Each voxel assigned to", 11.5), S("its closest habitat", 11.5)])
    box(px[3], top, pw, ph, WHITE, [])
    text(px[3], top + 10, pw, 22, [T("4   Habitat phenotype")])
    text(px[3] + 12, top + 50, pw - 24, 260, [
        S("Size of the H1 core"), S("Share of each habitat"), S("Habitat mixture (entropy)"),
        S("Boundary sharpness"), S("(assignment uncertainty)"), S("Spatial arrangement")])
    for a, b in zip(px[:-1], px[1:]):
        arrow([(a + pw, top + ph / 2), (b, top + ph / 2)])

    # ---- clinical question
    qy = 430
    box(640, qy, 790, 150, AMBER, [
        T("Clinical question", 14),
        S("Does the habitat phenotype separate ISUP ≥3 from ISUP 2 lesions,", 12.5),
        S("and does it add to age, PSA, PSA density, prostate volume and PI-RADS?", 12.5),
        S("Comparator: relative ADC of the lesion · patient-grouped cross-validation", 12.5)], rx=10)
    box(1450, qy, 240, 150, TEAL, [T("Robustness", 14), S("Bootstrap stability", 12), S("External transfer", 12),
                                    S("Contour–diffusion match", 12)], rx=10)
    arrow([(px[3] + pw / 2, top + ph), (px[3] + pw / 2, qy)])
    arrow([(px[3], top + ph + 22), (1035, top + ph + 22), (1035, qy)])

    legend_y = 620
    text(640, legend_y, 300, 22, [T("Habitats", 13)], anchor="start")
    for k, (color, label) in enumerate(zip(HABITAT_COLORS, [
            "H1  restricted-diffusion core", "H2  intermediate", "H3  least restricted"])):
        x = 640 + k * 350
        E.append(dict(kind="box", x=x, y=legend_y + 32, w=22, h=22, fill=color, stroke=color, ink=color,
                      lines=[], rx=4, sw=1, dashed=False))
        text(x + 30, legend_y + 32, 310, 22, [S(label, 12.5)], anchor="start")
    text(640, legend_y + 70, 1050, 60, [S("H1: lowest ADC and highest high-b-value signal. H2: intermediate ADC, lowest high-b-value signal. "
                                          "H3: highest ADC and T2 signal within the lesion.", 11.5)], anchor="start")
    return E, 1720, 900


# ---------------------------------------------------------------- writers
def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def svg(elements: list[dict], width: int, height: int, embed: bool = True) -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>',
           f'<rect width="{width}" height="{height}" fill="white"/>']

    def lines_svg(e, x, ink, anchor="middle"):
        lines = e["lines"]
        heights = [size * 1.35 for _, _, size in lines]
        y = e["y"] + (e["h"] - sum(heights)) / 2
        for (s, bold, size), h in zip(lines, heights):
            y += h
            if s:
                out.append(f'<text x="{x}" y="{y - size * 0.32:.1f}" font-family="{FONT}" font-size="{size}" '
                           f'font-weight="{"bold" if bold else "normal"}" fill="{ink}" text-anchor="{anchor}">'
                           f'{html.escape(s)}</text>')

    for e in elements:
        if e["kind"] == "box":
            dash = ' stroke-dasharray="6 4"' if e["dashed"] else ""
            out.append(f'<rect x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" rx="{e["rx"]}" '
                       f'fill="{e["fill"]}" stroke="{e["stroke"]}" stroke-width="{e["sw"]}"{dash}/>')
            if e["lines"]:
                lines_svg(e, e["x"] + e["w"] / 2, e["ink"])
        elif e["kind"] == "text":
            x = e["x"] + e["w"] / 2 if e["anchor"] == "middle" else e["x"]
            lines_svg(e, x, "#2C2C2A", e["anchor"])
        elif e["kind"] == "image":
            out.append(f'<image x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" '
                       f'preserveAspectRatio="xMidYMid meet" xlink:href="'
                       + (f'data:image/png;base64,{b64(e["path"])}' if embed else str(e["path"].resolve())) + '"/>')
        elif e["kind"] == "edge":
            pts = " ".join(f"{x},{y}" for x, y in e["points"])
            out.append(f'<polyline points="{pts}" fill="none" stroke="{e["color"]}" stroke-width="1.6" '
                       f'marker-end="url(#arrow)"/>')
    out.append("</svg>")
    return "\n".join(out)


def drawio(elements: list[dict], width: int, height: int) -> str:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']

    def value(lines):
        parts = []
        for s, bold, size in lines:
            s = html.escape(s) if s else "&nbsp;"
            parts.append(f'<font style="font-size:{size}px">{"<b>" + s + "</b>" if bold else s}</font>')
        return html.escape("<br>".join(parts), quote=True)

    for n, e in enumerate(elements, start=2):
        if e["kind"] in ("box", "text"):
            if e["kind"] == "box":
                style = (f"rounded=1;arcSize={min(30, int(100 * e['rx'] / max(min(e['w'], e['h']), 1)))};"
                         f"absoluteArcSize=0;whiteSpace=wrap;html=1;fillColor={e['fill']};strokeColor={e['stroke']};"
                         f"strokeWidth={e['sw']};fontColor={e['ink']};fontFamily=Helvetica;verticalAlign=middle;")
            else:
                align = "center" if e["anchor"] == "middle" else "left"
                style = (f"text;html=1;whiteSpace=wrap;fillColor=none;strokeColor=none;fontColor=#2C2C2A;"
                         f"fontFamily=Helvetica;align={align};verticalAlign=middle;")
            cells.append(f'<mxCell id="c{n}" value="{value(e["lines"])}" style="{style}" vertex="1" parent="1">'
                         f'<mxGeometry x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" as="geometry"/></mxCell>')
        elif e["kind"] == "image":
            style = f"shape=image;imageAspect=0;aspect=fixed;verticalLabelPosition=bottom;image=data:image/png,{b64(e['path'])};"
            cells.append(f'<mxCell id="c{n}" value="" style="{style}" vertex="1" parent="1">'
                         f'<mxGeometry x="{e["x"]}" y="{e["y"]}" width="{e["w"]}" height="{e["h"]}" as="geometry"/></mxCell>')
        elif e["kind"] == "edge":
            (x1, y1), (x2, y2) = e["points"][0], e["points"][-1]
            style = f"endArrow=block;endFill=1;html=1;strokeColor={e['color']};strokeWidth=1.6;rounded=0;"
            cells.append(f'<mxCell id="c{n}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                         f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
                         f'</mxGeometry></mxCell>')
    return ('<mxfile host="app.diagrams.net"><diagram name="Figure 1" id="figure1">'
            f'<mxGraphModel dx="{width}" dy="{height}" grid="1" gridSize="10" page="1" pageWidth="{width}" '
            f'pageHeight="{height}" math="0" shadow="0"><root>' + "".join(cells) +
            "</root></mxGraphModel></diagram></mxfile>")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/habitats_eau2027/figures"))
    out = resolve_project_path(parser.parse_args().output_dir)
    elements, width, height = layout(thumbnails(out / "fig1_assets"))
    (out / "fig1_study_overview.drawio").write_text(drawio(elements, width, height), encoding="utf-8")
    svg_path = out / "fig1_study_overview.svg"
    svg_path.write_text(svg(elements, width, height), encoding="utf-8")
    # Inkscape 0.92 here cannot load raster images: render shapes and text, then paste thumbnails.
    from PIL import Image

    scale = 2
    vector_only = [e for e in elements if e["kind"] != "image"]
    render_svg = out / "fig1_assets" / "render.svg"
    render_svg.write_text(svg(vector_only, width, height), encoding="utf-8")
    png = out / "fig1_study_overview.png"
    subprocess.run(["inkscape", "-z", str(render_svg), "-e", str(png), "-w", str(width * scale),
                    "-h", str(height * scale), "-b", "#ffffff"], check=True, capture_output=True)
    canvas = Image.open(png).convert("RGB")
    for e in elements:
        if e["kind"] == "image":
            thumb = Image.open(e["path"]).convert("RGB")
            thumb.thumbnail((int(e["w"] * scale), int(e["h"] * scale)), Image.LANCZOS)
            x = int(e["x"] * scale + (e["w"] * scale - thumb.width) / 2)
            y = int(e["y"] * scale + (e["h"] * scale - thumb.height) / 2)
            canvas.paste(thumb, (x, y))
    canvas.save(png, dpi=(192, 192))
    print(f"Wrote {png}, {svg_path.with_suffix('.drawio')}")


if __name__ == "__main__":
    main()
