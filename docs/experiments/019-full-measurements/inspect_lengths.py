import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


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
    import polars as pl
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
        pl,
        plt,
        traitlets,
    )


@app.cell
def _(mo):
    mo.md("""
    # Beetle length inspection

    **Length** line is cyan, **width** line is orange. Titles show predicted `length_cm` and species.
    """)
    return


@app.cell
def _(json, pathlib, pl):
    # Same list, same override rule as convert_to_cm.py, which is the authority: a tray
    # present in a later parquet replaces all of its rows from the earlier ones.
    parquet_fpaths = (
        pathlib.Path(
            "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/zl0jp66x.parquet"
        ),
        pathlib.Path(
            "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/zl0jp66x_recrop.parquet"
        ),
    )
    pxcm_fpath = pathlib.Path(
        "docs/experiments/018-scalebar-recrop/results/px_per_cm_final.json"
    )
    scalebar_suspect_px_per_cm = 700.0

    with pxcm_fpath.open() as _fd:
        _pxcm = json.load(_fd)
    scale_df = pl.DataFrame({
        "scale_key": list(_pxcm.keys()),
        "px_per_cm": [v["px_per_cm"] for v in _pxcm.values()],
        "px_per_cm_source": [v["source"] for v in _pxcm.values()],
    })

    _cols = [
        "beetle_id",
        "scientific_name",
        "group_img_basename",
        "img_fpath",
        "pred_coords_px",
    ]
    _raw = pl.read_parquet(parquet_fpaths[0], columns=_cols)
    for _fpath in parquet_fpaths[1:]:
        _newer = pl.read_parquet(_fpath, columns=_cols)
        _groups = _newer["group_img_basename"].unique().to_list()
        _raw = pl.concat([
            _raw.filter(~pl.col("group_img_basename").is_in(_groups)),
            _newer,
        ])
    _c = pl.col("pred_coords_px")
    _len_px = (
        (_c.arr.get(4) - _c.arr.get(6)) ** 2 + (_c.arr.get(5) - _c.arr.get(7)) ** 2
    ).sqrt()
    _wid_px = (
        (_c.arr.get(0) - _c.arr.get(2)) ** 2 + (_c.arr.get(1) - _c.arr.get(3)) ** 2
    ).sqrt()
    df = (
        _raw
        .with_columns(
            _len_px.alias("length_px"),
            _wid_px.alias("width_px"),
            pl
            .col("group_img_basename")
            .str.replace(r"_Tray\d+$", "")
            .alias("scale_key"),
        )
        .join(scale_df, on="scale_key", how="left")
        .with_columns(
            (pl.col("length_px") / pl.col("px_per_cm")).alias("length_cm"),
            (pl.col("length_px") / pl.col("width_px")).alias("lw_ratio"),
        )
        .with_columns(
            (pl.col("length_px") < pl.col("width_px")).alias("length_collapsed"),
            (pl.col("px_per_cm") > scalebar_suspect_px_per_cm).alias(
                "scalebar_suspect"
            ),
        )
    )
    return (df,)


@app.cell
def _(Image, ImageDraw, np):
    def draw_beetle(img_fpath: str, coords) -> Image.Image:
        """Draw predicted width (orange) and length (cyan) keypoints on a beetle crop."""
        im = Image.open(img_fpath).convert("RGB")
        dr = ImageDraw.Draw(im)
        c = np.asarray(coords, dtype=float)
        w = max(2, min(im.width, im.height) // 60)
        r = w + 1
        for (x0, y0, x1, y1), col in (
            ((c[0], c[1], c[2], c[3]), (255, 160, 0)),  # width
            ((c[4], c[5], c[6], c[7]), (0, 220, 255)),  # length
        ):
            dr.line([(x0, y0), (x1, y1)], fill=col, width=w)
            for x, y in ((x0, y0), (x1, y1)):
                dr.ellipse([x - r, y - r, x + r, y + r], fill=col)
        return im

    return (draw_beetle,)


@app.cell
def _(draw_beetle, plt):
    def montage(rows: list[dict], cols: int = 6, title: str = ""):
        n = len(rows)
        ncol = min(cols, n) if n else 1
        nrow = (n + ncol - 1) // ncol
        fig, axes = plt.subplots(
            nrow, ncol, figsize=(2.6 * ncol, 2.9 * nrow), squeeze=False
        )
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, rows):
            ax.imshow(draw_beetle(r["img_fpath"], r["pred_coords_px"]))
            lc = r["length_cm"]
            name = (r["scientific_name"] or "?")[:18]
            ax.set_title(f"{lc:.2f} cm\n{name}", fontsize=6)
        fig.suptitle(title, fontsize=11)
        return fig

    return (montage,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. Suspicious beetles
    """)
    return


@app.cell
def _(mo):
    thresh = mo.ui.slider(0.05, 0.6, value=0.2, step=0.01, label="length_cm below")
    n_susp = mo.ui.slider(6, 48, value=24, step=6, label="how many to show")
    susp_seed = mo.ui.number(value=0, label="sample seed")
    mo.hstack([thresh, n_susp, susp_seed])
    return n_susp, susp_seed, thresh


@app.cell
def _(df, mo, montage, n_susp, pl, susp_seed, thresh):
    sus = df.filter(pl.col("length_cm") < thresh.value)
    mo.stop(sus.height == 0, mo.md(f"_No beetles below {thresh.value} cm._"))
    samp = sus.sample(min(int(n_susp.value), sus.height), seed=int(susp_seed.value))
    montage(
        samp.to_dicts(),
        title=f"{sus.height} beetles < {thresh.value} cm (showing {samp.height})",
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. Inspect a whole tray
    """)
    return


@app.cell
def _(df, mo):
    trays = sorted(df["group_img_basename"].unique().to_list())
    tray_dd = mo.ui.dropdown(trays, value=None, label="Pick tray (blank = random)")
    tray_seed = mo.ui.number(value=0, label="random tray seed")
    mo.hstack([tray_dd, tray_seed])
    return tray_dd, tray_seed, trays


@app.cell
def _(df, mo, montage, np, pl, tray_dd, tray_seed, trays):
    tray = (
        tray_dd.value
        or trays[int(np.random.default_rng(int(tray_seed.value)).integers(len(trays)))]
    )
    sub = df.filter(pl.col("group_img_basename") == tray).sort("beetle_id")
    rows = sub.head(48).to_dicts()
    extra = f" (showing first 48 of {sub.height})" if sub.height > 48 else ""
    mo.vstack([
        mo.md(f"**{tray}** -- {sub.height} beetles{extra}"),
        montage(rows, title=tray[:60]),
    ])
    return


@app.cell
def _(json, mo, pathlib):
    review_fpath = pathlib.Path(
        "docs/experiments/019-full-measurements/results/review_decisions.json"
    )
    _init = (
        json.loads(review_fpath.read_text())
        if review_fpath.exists()
        else {"length": {}, "scalebar": {}}
    )
    get_rev, set_rev = mo.state(_init)

    def save_decision(category: str, key: str, decision: str) -> None:
        r = get_rev()
        merged = {**r, category: {**r.get(category, {}), key: decision}}
        set_rev(merged)
        review_fpath.write_text(json.dumps(merged, indent=2))

    return get_rev, save_decision


@app.cell
def _(Image, ImageDraw, io, np):
    def to_png(im: "Image.Image") -> bytes:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def draw_scalebar(crop_fpath: str, pts) -> bytes:
        im = Image.open(crop_fpath).convert("RGB")
        dr = ImageDraw.Draw(im)
        p = np.asarray(pts, dtype=float)
        w = max(3, min(im.width, im.height) // 120)
        dr.line([(p[0, 0], p[0, 1]), (p[1, 0], p[1, 1])], fill=(0, 220, 255), width=w)
        r = w + 2
        for x, y in p:
            dr.ellipse([x - r, y - r, x + r, y + r], fill=(0, 220, 255))
        return to_png(im)

    return draw_scalebar, to_png


@app.cell
def _(anywidget, traitlets):
    class ImageClicker(anywidget.AnyWidget):
        """Click up to two points on an image; reports them in image-pixel coords."""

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
              ctx.beginPath(); ctx.arc(p[0]*sx, p[1]*sy, 5, 0, 2*Math.PI); ctx.fill();
            }
          }
          img.addEventListener('load', redraw);
          if (img.complete) redraw();
          img.addEventListener('click', (e) => {
            const r = img.getBoundingClientRect();
            const x = (e.clientX - r.left) / img.clientWidth * img.naturalWidth;
            const y = (e.clientY - r.top) / img.clientHeight * img.naturalHeight;
            let pts = model.get('points').slice();
            if (pts.length >= 2) pts = [];
            pts.push([x, y]);
            model.set('points', pts); model.save_changes(); redraw();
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
def _(json, pathlib):
    corrections_fpath = pathlib.Path(
        "docs/experiments/019-full-measurements/results/scalebar_corrections.json"
    )

    def save_redraw(scale_key: str, px_per_cm: float) -> None:
        cur = (
            json.loads(corrections_fpath.read_text())
            if corrections_fpath.exists()
            else {}
        )
        cur[scale_key] = px_per_cm
        corrections_fpath.write_text(json.dumps(cur, indent=2))

    return corrections_fpath, save_redraw


@app.cell
def _(pl):
    def compute_reviewed(df, rev, corr):
        """Apply review decisions + redraws -> df with recomputed length_cm and `keep`."""
        len_dec = rev.get("length", {})
        sb_dec = rev.get("scalebar", {})
        ld = pl.DataFrame(
            {"img_fpath": list(len_dec), "len_decision": list(len_dec.values())},
            schema={"img_fpath": pl.String, "len_decision": pl.String},
        )
        sd = pl.DataFrame(
            {"scale_key": list(sb_dec), "sb_decision": list(sb_dec.values())},
            schema={"scale_key": pl.String, "sb_decision": pl.String},
        )
        cd = pl.DataFrame(
            {"scale_key": list(corr), "px_per_cm_redrawn": list(corr.values())},
            schema={"scale_key": pl.String, "px_per_cm_redrawn": pl.Float64},
        )
        out = (
            df
            .join(ld, on="img_fpath", how="left")
            .join(sd, on="scale_key", how="left")
            .join(cd, on="scale_key", how="left")
            .with_columns(
                pl.coalesce("px_per_cm_redrawn", "px_per_cm").alias("px_per_cm")
            )
            .with_columns(
                (pl.col("length_px") / pl.col("px_per_cm")).alias("length_cm"),
                pl.col("px_per_cm_redrawn").is_not_null().alias("scalebar_redrawn"),
            )
        )
        return out.with_columns(
            pl
            .when(pl.col("len_decision").is_not_null())
            .then(pl.col("len_decision") == "good")
            .otherwise(~pl.col("length_collapsed"))
            .alias("length_ok"),
            pl
            .when(pl.col("scalebar_redrawn"))
            .then(True)
            .when(pl.col("sb_decision").is_not_null())
            .then(pl.col("sb_decision") == "good")
            .otherwise(~pl.col("scalebar_suspect"))
            .alias("scalebar_ok"),
        ).with_columns(
            (
                pl.col("length_ok")
                & pl.col("scalebar_ok")
                & pl.col("length_cm").is_not_null()
            ).alias("keep")
        )

    return (compute_reviewed,)


@app.cell
def _(mo):
    mo.md("""
    ## 3. Review suspicious lengths

    Beetles whose **length looks too short**: either shorter than the width, or a tiny absolute length (`length_px < 20`, e.g. a collapsed prediction). Raise the slider to also pull in near-collapses (length only slightly longer than width). Mark **GOOD** to keep, **BAD** to exclude.
    """)
    return


@app.cell
def _(mo):
    lw_thresh = mo.ui.slider(
        1.0, 1.3, value=1.0, step=0.02, label="review beetles with length/width below"
    )
    lw_thresh
    return (lw_thresh,)


@app.cell
def _(df, lw_thresh, pl):
    collapsed = df.filter(
        (pl.col("lw_ratio") < lw_thresh.value) | (pl.col("length_px") < 20)
    ).sort("length_cm")
    return (collapsed,)


@app.cell
def _(mo):
    get_li, set_li = mo.state(0)
    return get_li, set_li


@app.cell
def _(collapsed, draw_beetle, get_li, get_rev, mo, to_png):
    mo.stop(collapsed.height == 0, mo.md("_No collapsed-length beetles._"))
    _i = max(0, min(get_li(), collapsed.height - 1))
    _row = collapsed.row(_i, named=True)
    _dec = get_rev().get("length", {}).get(_row["img_fpath"], "unreviewed")
    _done = len(get_rev().get("length", {}))
    mo.vstack([
        mo.md(
            f"### {_i + 1} / {collapsed.height}  ---  decision: **{_dec}**  ({_done} reviewed)"
        ),
        mo.md(
            f"{_row['scientific_name'] or '?'} | length_px={_row['length_px']:.0f} "
            f"width_px={_row['width_px']:.0f} lw={_row['lw_ratio']:.2f} | {_row['length_cm']:.3f} cm"
        ),
        mo.image(
            to_png(draw_beetle(_row["img_fpath"], _row["pred_coords_px"])), width=400
        ),
    ])
    return


@app.cell
def _(collapsed, get_li, mo, save_decision, set_li):
    def _record(decision):
        _i = max(0, min(get_li(), collapsed.height - 1))
        save_decision("length", collapsed.row(_i, named=True)["img_fpath"], decision)
        set_li(_i + 1)

    _good = mo.ui.button(label="GOOD (keep)", on_change=lambda _v: _record("good"))
    _bad = mo.ui.button(label="BAD (exclude)", on_change=lambda _v: _record("bad"))
    _back = mo.ui.button(
        label="< back", on_change=lambda _v: set_li(max(0, get_li() - 1))
    )
    _skip = mo.ui.button(label="skip >", on_change=lambda _v: set_li(get_li() + 1))
    mo.hstack([_back, _good, _bad, _skip], justify="start")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Review suspect scalebars

    Each is a group image whose `px/cm` is far above typical (likely a bad scalebar crop). The cyan line is the model's predicted 1 cm. **GOOD** keeps the px/cm (its beetles stay); **BAD** excludes that image's beetles.
    """)
    return


@app.cell
def _(df, json, pathlib, pl):
    _model = json.loads(
        pathlib.Path(
            "docs/experiments/018-scalebar-recrop/results/px_per_cm.json"
        ).read_text()
    )
    _keys = df.filter(pl.col("scalebar_suspect"))["scale_key"].unique().sort().to_list()
    sb_items = [
        {
            "scale_key": k,
            "crop_fpath": _model[k]["crop_fpath"],
            "scalebar_pts": _model[k]["scalebar_pts"],
            "px_per_cm": _model[k]["px_per_cm"],
        }
        for k in _keys
        if k in _model
    ]
    return (sb_items,)


@app.cell
def _(mo):
    get_si, set_si = mo.state(0)
    return get_si, set_si


@app.cell
def _(draw_scalebar, get_rev, get_si, mo, sb_items):
    mo.stop(len(sb_items) == 0, mo.md("_No suspect scalebars._"))
    _i = max(0, min(get_si(), len(sb_items) - 1))
    _it = sb_items[_i]
    _dec = get_rev().get("scalebar", {}).get(_it["scale_key"], "unreviewed")
    _done = len(get_rev().get("scalebar", {}))
    mo.vstack([
        mo.md(
            f"### {_i + 1} / {len(sb_items)}  ---  decision: **{_dec}**  ({_done} reviewed)"
        ),
        mo.md(f"{_it['scale_key'][:60]} | px/cm = {_it['px_per_cm']:.1f}"),
        mo.image(draw_scalebar(_it["crop_fpath"], _it["scalebar_pts"]), width=460),
    ])
    return


@app.cell
def _(get_si, mo, save_decision, sb_items, set_si):
    def _record(decision):
        _i = max(0, min(get_si(), len(sb_items) - 1))
        save_decision("scalebar", sb_items[_i]["scale_key"], decision)
        set_si(_i + 1)

    _good = mo.ui.button(
        label="GOOD (keep px/cm)", on_change=lambda _v: _record("good")
    )
    _bad = mo.ui.button(
        label="BAD (exclude image)", on_change=lambda _v: _record("bad")
    )
    _back = mo.ui.button(
        label="< back", on_change=lambda _v: set_si(max(0, get_si() - 1))
    )
    _skip = mo.ui.button(label="skip >", on_change=lambda _v: set_si(get_si() + 1))
    mo.hstack([_back, _good, _bad, _skip], justify="start")
    return


@app.cell
def _(Image, ImageClicker, base64, get_si, io, mo, sb_items):
    mo.stop(len(sb_items) == 0, mo.md(""))
    _i = max(0, min(get_si(), len(sb_items) - 1))
    with Image.open(sb_items[_i]["crop_fpath"]) as _im:
        _rgb = _im.convert("RGB")
    _max_w = 1000
    _disp = (
        _rgb.resize((_max_w, round(_rgb.height * _max_w / _rgb.width)))
        if _rgb.width > _max_w
        else _rgb
    )
    sb_scale = _rgb.width / _disp.width
    _buf = io.BytesIO()
    _disp.save(_buf, format="JPEG", quality=85)
    _url = "data:image/jpeg;base64," + base64.b64encode(_buf.getvalue()).decode()
    sb_clicker = mo.ui.anywidget(ImageClicker(src=_url))
    mo.vstack([
        mo.md(
            "**Redraw** the bad scalebar -- click the two ends of the 1 cm span, then **Save redraw**."
        ),
        sb_clicker,
    ])
    return sb_clicker, sb_scale


@app.cell
def _(get_si, mo, save_redraw, sb_clicker, sb_items, sb_scale, set_si):
    def _do_save(_v):
        _pts = sb_clicker.value["points"]
        if len(_pts) != 2:
            return
        _i = max(0, min(get_si(), len(sb_items) - 1))
        _d = (
            (_pts[0][0] - _pts[1][0]) ** 2 + (_pts[0][1] - _pts[1][1]) ** 2
        ) ** 0.5 * sb_scale
        save_redraw(sb_items[_i]["scale_key"], float(_d))
        set_si(_i + 1)

    _save = mo.ui.button(label="Save redraw -> px/cm", on_change=_do_save)
    _save
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. Apply decisions and write the reviewed CSV

    `keep` = length OK (reviewed good, else not collapsed) AND scalebar OK (reviewed good, else not suspect). Unreviewed flagged rows stay excluded.
    """)
    return


@app.cell
def _(mo):
    apply_btn = mo.ui.run_button(label="Apply decisions -> write reviewed CSV")
    apply_btn
    return (apply_btn,)


@app.cell
def _(
    apply_btn,
    compute_reviewed,
    corrections_fpath,
    df,
    get_rev,
    json,
    mo,
    pathlib,
    pl,
):
    mo.stop(not apply_btn.value, mo.md("_Press the button to write the reviewed CSV._"))

    _rev = get_rev()
    _corr = (
        json.loads(corrections_fpath.read_text()) if corrections_fpath.exists() else {}
    )
    out = compute_reviewed(df, _rev, _corr).drop("pred_coords_px")

    _res = pathlib.Path("docs/experiments/019-full-measurements/results")
    out.write_csv(_res / "beetle_lengths_cm_reviewed.csv")
    out.filter(pl.col("keep")).drop(
        "len_decision",
        "sb_decision",
        "px_per_cm_redrawn",
        "length_ok",
        "scalebar_ok",
        "keep",
    ).write_csv(_res / "beetle_lengths_cm_reviewed_clean.csv")

    mo.md(
        f"Wrote **{out.height}** rows; kept **{out.filter(pl.col('keep')).height}**. "
        f"Applied: {len(_rev.get('length', {}))} length, "
        f"{len(_rev.get('scalebar', {}))} scalebar decisions, {len(_corr)} redraws."
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Recheck kept-but-impossible beetles

    Beetles that currently **pass** review yet still look wrong: `length_px < width_px` or `length_cm < 0.05` (e.g. a marked-GOOD that should be BAD, or a tiny near-collapse). Mark **BAD** to drop them, **GOOD** to confirm. Re-run §5 afterward.
    """)
    return


@app.cell
def _(compute_reviewed, corrections_fpath, df, get_rev, json, pl):
    _corr = (
        json.loads(corrections_fpath.read_text()) if corrections_fpath.exists() else {}
    )
    recheck = (
        compute_reviewed(df, get_rev(), _corr)
        .filter(
            pl.col("keep")
            & (
                (pl.col("length_px") < pl.col("width_px"))
                | (pl.col("length_cm") < 0.05)
            )
        )
        .sort("length_cm")
    )
    return (recheck,)


@app.cell
def _(mo):
    get_ri, set_ri = mo.state(0)
    return get_ri, set_ri


@app.cell
def _(draw_beetle, get_rev, get_ri, mo, recheck, to_png):
    mo.stop(recheck.height == 0, mo.md("_No kept-but-impossible beetles. Clean!_"))
    _i = max(0, min(get_ri(), recheck.height - 1))
    _row = recheck.row(_i, named=True)
    _dec = get_rev().get("length", {}).get(_row["img_fpath"], "unreviewed")
    mo.vstack([
        mo.md(
            f"### {_i + 1} / {recheck.height}  ---  current length decision: **{_dec}**"
        ),
        mo.md(
            f"{_row['scientific_name'] or '?'} | length_px={_row['length_px']:.0f} "
            f"width_px={_row['width_px']:.0f} lw={_row['lw_ratio']:.2f} | {_row['length_cm']:.3f} cm"
        ),
        mo.image(
            to_png(draw_beetle(_row["img_fpath"], _row["pred_coords_px"])), width=400
        ),
    ])
    return


@app.cell
def _(get_ri, mo, recheck, save_decision, set_ri):
    def _record(decision):
        _i = max(0, min(get_ri(), recheck.height - 1))
        save_decision("length", recheck.row(_i, named=True)["img_fpath"], decision)
        set_ri(_i + 1)

    _good = mo.ui.button(label="GOOD (keep)", on_change=lambda _v: _record("good"))
    _bad = mo.ui.button(label="BAD (exclude)", on_change=lambda _v: _record("bad"))
    _back = mo.ui.button(
        label="< back", on_change=lambda _v: set_ri(max(0, get_ri() - 1))
    )
    _skip = mo.ui.button(label="skip >", on_change=lambda _v: set_ri(get_ri() + 1))
    mo.hstack([_back, _good, _bad, _skip], justify="start")
    return


if __name__ == "__main__":
    app.run()
