"""Manual scalebar endpoint annotation for the px_per_cm edge cases.

A handful of images got a bad/absent model px_per_cm:
  - 3 "collapsed" predictions where the model put both endpoints on the same
    tick (px_per_cm ~20-26 vs median ~335).
  - 2 images whose scalebar detection returned an empty box, so no crop exists.
  - 3 from the manual body-size recheck whose endpoints are visibly shifted off
    the 0 and 1 ticks, so px_per_cm is plausible but wrong.

This marimo notebook shows each one and lets you click the two endpoints of the
1 cm span. px_per_cm is the pixel distance between them. Because crops and full
images are stored at native resolution, the distance is in original-image pixels
either way (full images are displayed downscaled, with the scale undone here).

Results are merged into px_per_cm_manual.json, keyed by image stem, ready to be
layered over the model results in the conversion step.

Run with:
    uv run marimo edit docs/experiments/018-scalebar-recrop/annotate_edge_cases.py
"""

import marimo

__generated_with = "0.19.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import base64
    import io
    import json
    import pathlib

    import anywidget
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import traitlets
    from PIL import Image, ImageDraw

    return (
        Image,
        ImageDraw,
        anywidget,
        base64,
        io,
        json,
        mo,
        np,
        pathlib,
        plt,
        traitlets,
    )


@app.cell
def _(mo):
    mo.md("""
    # Annotate scalebar edge cases

    Pick an image, then **click the two endpoints of the 1 cm span** (e.g. the `0` tick and the `1` tick, or the two caps of the `1cm` bracket). A third click clears and starts over. When the cyan line looks right, hit **Save**.
    """)
    return


@app.cell
def _(pathlib):
    _SCALEBARS_DPATH = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/scalebars"
    )
    _FINAL = pathlib.Path("/fs/ess/PAS2136/CarabidImaging/Images/FinalImages")

    # Each edge case: a crop (collapsed predictions) or a full image (no crop).
    edge_cases = [
        {
            "stem": "Cyclotrachelus_torvus-Atray-Y2019-NEON.BET.D09.005501-NEON.BET.D09.005596",
            "img_fpath": _SCALEBARS_DPATH
            / "Cyclotrachelus_torvus-Atray-Y2019-NEON.BET.D09.005501-NEON.BET.D09.005596_scalebar.png",
            "kind": "crop",
        },
        {
            "stem": "Badister_grandiceps-Ctray-Y2018-NEON.BET.D05.004540",
            "img_fpath": _SCALEBARS_DPATH
            / "Badister_grandiceps-Ctray-Y2018-NEON.BET.D05.004540_scalebar.png",
            "kind": "crop",
        },
        {
            "stem": "Amara_conflata-Ctray-Y2019-NEON.BET.D16.002739-NEON.BET.D16.002753",
            "img_fpath": _SCALEBARS_DPATH
            / "Amara_conflata-Ctray-Y2019-NEON.BET.D16.002739-NEON.BET.D16.002753_scalebar.png",
            "kind": "crop",
        },
        {
            "stem": "Notiophilus_aeneus-Btray-Y2019-NEON.BET.D07.005715-NEON.BET.D07.006384",
            "img_fpath": _FINAL
            / "SmallBeetles/Notiophilus_aeneus-Btray-Y2019-NEON.BET.D07.005715-NEON.BET.D07.006384.png",
            "kind": "full",
        },
        {
            "stem": "Poecilus_chalcites-Atray-Y2019-NEON.BET.D06.005283-NEON.BET.D06.005545",
            "img_fpath": _FINAL
            / "ABTrays/Poecilus_chalcites-Atray-Y2019-NEON.BET.D06.005283-NEON.BET.D06.005545.png",
            "kind": "full",
        },
        # Flagged during the manual body-size recheck: endpoints sit off the 0/1 ticks.
        {
            "stem": "Pterostichus_serripes-Ctray-Y2021-NEON.BET.D17.002162-NEON.BET.D17.002176",
            "img_fpath": _SCALEBARS_DPATH
            / "Pterostichus_serripes-Ctray-Y2021-NEON.BET.D17.002162-NEON.BET.D17.002176_scalebar.png",
            "kind": "crop",
        },
        {
            "stem": "Amara_obesa-Btray-Y2019-NEON.BET.D09.004811-NEON.BET.D09.005580",
            "img_fpath": _SCALEBARS_DPATH
            / "Amara_obesa-Btray-Y2019-NEON.BET.D09.004811-NEON.BET.D09.005580_scalebar.png",
            "kind": "crop",
        },
        {
            "stem": "Galerita_bicolor-Btray-Y2022-NEON.BET.D07.012410-NEON.BET.D07.014012",
            "img_fpath": _SCALEBARS_DPATH
            / "Galerita_bicolor-Btray-Y2022-NEON.BET.D07.012410-NEON.BET.D07.014012_scalebar.png",
            "kind": "crop",
        },
    ]
    for _c in edge_cases:
        assert _c["img_fpath"].exists(), f"Missing image: {_c['img_fpath']}"

    out_fpath = pathlib.Path(
        "docs/experiments/018-scalebar-recrop/results/px_per_cm_manual.json"
    )
    # Max display width for full images, min display width for crops -- crops are only
    # ~500px wide, so upscaling them makes each click land within a native pixel.
    full_display_w = 2200
    crop_display_w = 1400
    return crop_display_w, edge_cases, full_display_w, out_fpath


@app.cell
def _(anywidget, traitlets):
    class ImageClicker(anywidget.AnyWidget):
        """Click up to two points on an image; reports them in the image's pixel coords."""

        _esm = """
        function render({ model, el }) {
          const wrap = document.createElement('div');
          wrap.style.position = 'relative';
          wrap.style.display = 'inline-block';
          const img = document.createElement('img');
          img.src = model.get('src');
          img.style.maxWidth = '100%';
          img.style.cursor = 'crosshair';
          wrap.appendChild(img);
          const cv = document.createElement('canvas');
          cv.style.position = 'absolute';
          cv.style.left = '0'; cv.style.top = '0';
          cv.style.pointerEvents = 'none';
          wrap.appendChild(cv);
          el.appendChild(wrap);

          function redraw() {
            cv.width = img.clientWidth; cv.height = img.clientHeight;
            const ctx = cv.getContext('2d');
            ctx.clearRect(0, 0, cv.width, cv.height);
            const pts = model.get('points');
            const sx = img.clientWidth / img.naturalWidth;
            const sy = img.clientHeight / img.naturalHeight;
            ctx.strokeStyle = '#00dcff'; ctx.fillStyle = '#00dcff'; ctx.lineWidth = 2;
            if (pts.length === 2) {
              ctx.beginPath();
              ctx.moveTo(pts[0][0]*sx, pts[0][1]*sy);
              ctx.lineTo(pts[1][0]*sx, pts[1][1]*sy);
              ctx.stroke();
            }
            for (const p of pts) {
              ctx.beginPath();
              ctx.arc(p[0]*sx, p[1]*sy, 5, 0, 2*Math.PI);
              ctx.fill();
            }
          }

          img.addEventListener('load', redraw);
          if (img.complete) redraw();
          window.addEventListener('resize', redraw);

          img.addEventListener('click', (e) => {
            const r = img.getBoundingClientRect();
            const x = (e.clientX - r.left) / img.clientWidth * img.naturalWidth;
            const y = (e.clientY - r.top) / img.clientHeight * img.naturalHeight;
            let pts = model.get('points').slice();
            if (pts.length >= 2) pts = [];
            pts.push([x, y]);
            model.set('points', pts);
            model.save_changes();
            redraw();
          });

          model.on('change:src', () => { img.src = model.get('src'); model.set('points', []); model.save_changes(); });
          model.on('change:points', redraw);
        }
        export default { render };
        """
        src = traitlets.Unicode("").tag(sync=True)
        points = traitlets.List([]).tag(sync=True)

    return (ImageClicker,)


@app.cell
def _(edge_cases, mo):
    selector = mo.ui.dropdown(
        {c["stem"]: i for i, c in enumerate(edge_cases)},
        value=edge_cases[0]["stem"],
        label="Image",
    )
    selector
    return (selector,)


@app.cell
def _(Image, base64, crop_display_w, edge_cases, full_display_w, io, selector):
    case = edge_cases[selector.value]
    with Image.open(case["img_fpath"]) as _im:
        rgb = _im.convert("RGB")
        native_w = rgb.width
        if case["kind"] == "full" and rgb.width > full_display_w:
            disp_w = full_display_w
        elif case["kind"] == "crop" and rgb.width < crop_display_w:
            disp_w = crop_display_w
        else:
            disp_w = rgb.width
        disp = rgb.resize(
            (disp_w, round(rgb.height * disp_w / rgb.width)),
            Image.Resampling.BILINEAR,
        )
    # Clicks come back in displayed-image pixels; multiply by this to get native px.
    scale = native_w / disp.width
    _buf = io.BytesIO()
    disp.save(_buf, format="JPEG", quality=90)
    data_url = "data:image/jpeg;base64," + base64.b64encode(_buf.getvalue()).decode()
    return case, data_url, scale


@app.cell
def _(ImageClicker, data_url, mo):
    clicker = mo.ui.anywidget(ImageClicker(src=data_url))
    clicker
    return (clicker,)


@app.cell
def _(clicker, mo, np, scale):
    pts = clicker.value["points"]
    if len(pts) == 2:
        pts_native = [[p[0] * scale, p[1] * scale] for p in pts]
        px_per_cm = float(np.linalg.norm(np.array(pts[1]) - np.array(pts[0])) * scale)
        status = mo.md(f"## px/cm = **{px_per_cm:.1f}**  ({len(pts)}/2 points)")
    else:
        pts_native = None
        px_per_cm = None
        status = mo.md(f"_Click two endpoints ({len(pts)}/2 placed)._")
    status
    return px_per_cm, pts_native


@app.cell
def _(mo):
    save_button = mo.ui.run_button(label="Save this px/cm")
    save_button
    return (save_button,)


@app.cell
def _(case, json, mo, out_fpath, px_per_cm, pts_native, save_button, scale):
    mo.stop(not save_button.value, mo.md("_Place two points, then press Save._"))
    mo.stop(px_per_cm is None, mo.md("**Need two points before saving.**"))

    manual = {}
    if out_fpath.exists():
        with out_fpath.open() as _fd:
            manual = json.load(_fd)
    manual[case["stem"]] = {
        "px_per_cm": px_per_cm,
        "scalebar_pts": pts_native,
        "source": "manual",
        "img_fpath": str(case["img_fpath"]),
        "display_scale": scale,
    }
    out_fpath.parent.mkdir(parents=True, exist_ok=True)
    with out_fpath.open("w") as _fd:
        json.dump(manual, _fd, indent=2)
    mo.md(f"Saved **{case['stem']}** -> {px_per_cm:.1f} px/cm ({len(manual)} total)")
    return


@app.cell
def _(json, mo, out_fpath):
    if out_fpath.exists():
        with out_fpath.open() as _fd:
            _saved = json.load(_fd)
        _rows = "\n".join(f"| {k} | {v['px_per_cm']:.1f} |" for k, v in _saved.items())
        _view = mo.md(f"### Saved corrections\n\n| image | px/cm |\n|---|---|\n{_rows}")
    else:
        _view = mo.md("_No corrections saved yet._")
    _view
    return


@app.cell
def _(Image, json, mo, np, out_fpath, plt, save_button):
    save_button  # re-run this verification plot after each save.
    mo.stop(not out_fpath.exists(), mo.md("_Nothing saved to verify yet._"))
    with out_fpath.open() as _fd:
        _saved = json.load(_fd)
    _items = [(k, v) for k, v in _saved.items() if v.get("scalebar_pts")]
    mo.stop(
        not _items,
        mo.md("_No saved endpoints yet -- re-click each image and Save to populate._"),
    )

    _fig, _axes = plt.subplots(
        1, len(_items), figsize=(4 * len(_items), 4), squeeze=False
    )
    for _ax, (_stem, _rec) in zip(_axes[0], _items, strict=True):
        with Image.open(_rec["img_fpath"]) as _im:
            _rgb = _im.convert("RGB")
        _s = min(700, _rgb.width) / _rgb.width
        _disp = _rgb.resize((round(_rgb.width * _s), round(_rgb.height * _s)))
        _pts = np.array(_rec["scalebar_pts"]) * _s
        _ax.imshow(_disp)
        _ax.plot(_pts[:, 0], _pts[:, 1], "-o", color="cyan", lw=2, ms=5)
        _ax.set_title(f"{_stem[:22]}\n{_rec['px_per_cm']:.1f} px/cm", fontsize=8)
        _ax.axis("off")
    _fig
    return


if __name__ == "__main__":
    app.run()
