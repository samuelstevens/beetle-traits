import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


@app.cell
def _():
    import pathlib
    import re
    from collections import defaultdict

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    return alt, defaultdict, mo, np, pathlib, pl, re


@app.cell
def _(mo):
    mo.md("""
    # Experiment 016: Linear probe for body size from low-rank PCA subspace

    Tests the analog of Proposition 4: if body size is a high-variance direction in DINOv2 representation space (supported by many correlated visual features), then a linear probe trained on a rank-r PCA projection should achieve error decaying roughly as 1/r.

    **Model:** DINOv3 ViT-L/16, d_model=1024, layers 21 and 23.
    **Data:** 594 labeled BioRepo val specimens matched to shard embeddings (~588 match).
    **Method:** For each rank r, project CLS embeddings to r PCA dimensions, then 5-fold cross-validated ridge regression to predict gt_width_cm. Plot RMSE and R^2 vs r on log-log scale.
    """)
    return


@app.cell
def _(pathlib, pl, re):
    CROPPED_DPATH = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/Output-Merged/Cropped/cropped"
    )
    SHARDS_DPATH = pathlib.Path(
        "/fs/scratch/PAS2136/cain429/saev-beetles/saev/shards/86d90ce6"
    )
    LABELED_FPATH = pathlib.Path(
        "docs/experiments/011-round2-results/results/1ykzeqat.parquet"
    )
    assert CROPPED_DPATH.exists(), f"Cropped images dir not found: '{CROPPED_DPATH}'"
    assert SHARDS_DPATH.exists(), f"Shards dir not found: '{SHARDS_DPATH}'"
    assert LABELED_FPATH.exists(), f"Labeled parquet not found: '{LABELED_FPATH}'"

    labeled_df = pl.read_parquet(LABELED_FPATH)

    def _extract_bid(name: str) -> str | None:
        m = re.search(r"NEON\.BET\.\w+\.\d+", name)
        return m.group(0) if m else None

    # Build file index: sorted path -> global index (matches ImgFolder ordering)
    _all_files = sorted(CROPPED_DPATH.rglob("*.png"))
    _file_to_idx = {f: i for i, f in enumerate(_all_files)}

    # Map beetle_id -> shard directory
    _shard_dir_by_bid = {
        _extract_bid(d.name): d
        for d in sorted(CROPPED_DPATH.iterdir())
        if _extract_bid(d.name)
    }

    # Match each labeled specimen to a global shard file index
    specimen_records: list[dict] = []
    for _row in labeled_df.iter_rows(named=True):
        _img_p = pathlib.Path(_row["img_fpath"])
        _bid = _extract_bid(_img_p.parent.name)
        _shard_dir = _shard_dir_by_bid.get(_bid) if _bid else None
        if _shard_dir is None:
            continue
        _suffix = _img_p.stem.split("_")[-1]
        _candidates = list(_shard_dir.glob(f"*_{_suffix}.png"))
        if not _candidates:
            continue
        _global_idx = _file_to_idx.get(_candidates[0])
        if _global_idx is None:
            continue
        specimen_records.append({
            "global_idx": _global_idx,
            "gt_width_cm": _row["gt_width_cm"],
            "gt_length_cm": _row["gt_length_cm"],
            "scientific_name": _row["scientific_name"],
        })

    assert len(specimen_records) > 0, "No specimens matched to shards."
    return CROPPED_DPATH, LABELED_FPATH, SHARDS_DPATH, labeled_df, specimen_records


@app.cell
def _(mo):
    layer = mo.ui.dropdown(
        options={"Layer 21": 0, "Layer 23 (last)": 1},
        value="Layer 23 (last)",
        label="DINOv3 layer",
    )
    layer


@app.cell
def _(defaultdict, layer, mo, np, specimen_records, SHARDS_DPATH):
    _EXAMPLES_PER_SHARD = 4669
    _N_LAYERS = 2
    _TOKENS_PER_EXAMPLE = 257  # 256 patch + 1 CLS
    _D_MODEL = 1024
    _LAYER_IDX = layer.value
    _SHARD_SHAPE = (_EXAMPLES_PER_SHARD, _N_LAYERS, _TOKENS_PER_EXAMPLE, _D_MODEL)

    # Group specimens by shard to minimize memmap calls
    _by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for _emb_i, _rec in enumerate(specimen_records):
        _shard_i = _rec["global_idx"] // _EXAMPLES_PER_SHARD
        _offset = _rec["global_idx"] % _EXAMPLES_PER_SHARD
        _by_shard[_shard_i].append((_emb_i, _offset))

    _n = len(specimen_records)
    cls_embs = np.zeros((_n, _D_MODEL), dtype=np.float32)

    with mo.status.progress_bar(
        total=len(_by_shard), title="Loading CLS embeddings from shards"
    ) as _bar:
        for _shard_i, _group in sorted(_by_shard.items()):
            _shard_bin = SHARDS_DPATH / f"acts{_shard_i:06d}.bin"
            _arr = np.memmap(_shard_bin, dtype="float32", mode="r", shape=_SHARD_SHAPE)
            for _emb_i, _offset in _group:
                cls_embs[_emb_i] = _arr[_offset, _LAYER_IDX, 0, :]
            del _arr
            _bar.update()

    sizes_cm = np.array([r["gt_width_cm"] for r in specimen_records], dtype=np.float32)
    return cls_embs, sizes_cm


@app.cell
def _(cls_embs, mo, np, sizes_cm):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Must shuffle: specimens are sorted alphabetically by species, so
    # unshuffled folds have very different size distributions and give
    # spuriously negative R^2.
    _cv = KFold(n_splits=5, shuffle=True, random_state=0)
    # Cap at n_train (80% of n) to avoid PCA rank > n_samples error in each fold
    _n_train = int(len(sizes_cm) * 0.8)
    _max_rank = min(_n_train - 1, cls_embs.shape[1])
    _ranks = [r for r in [1, 2, 4, 8, 16, 32, 64, 128, 256, 466] if r <= _max_rank]

    _results = []
    with mo.status.progress_bar(total=len(_ranks), title="Probing ranks") as _bar:
        for _r in _ranks:
            _pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=_r, random_state=0)),
                ("ridge", RidgeCV(alphas=np.logspace(-4, 6, 30))),
            ])
            _scores = cross_val_score(
                _pipe, cls_embs, sizes_cm, cv=_cv, scoring="neg_mean_squared_error"
            )
            _r2_scores = cross_val_score(
                _pipe, cls_embs, sizes_cm, cv=_cv, scoring="r2"
            )
            _results.append({
                "rank": _r,
                "rmse": float(np.sqrt(-_scores.mean())),
                "rmse_std": float(np.sqrt(_scores.std())),
                "r2": float(_r2_scores.mean()),
                "r2_std": float(_r2_scores.std()),
            })
            _bar.update()

    import polars as _pl

    probe_results = _pl.DataFrame(_results)
    return (probe_results,)


@app.cell
def _(alt, mo, np, probe_results):
    # log-log RMSE vs rank with 1/r reference line
    _ref_r = probe_results["rank"].to_numpy().astype(float)
    _rmse0 = probe_results["rmse"][0]
    _ref_df = __import__("polars").DataFrame({
        "rank": _ref_r,
        "rmse": _rmse0 / _ref_r * _ref_r[0],  # constant = RMSE at rank 1
    })

    _rmse_chart = (
        alt
        .Chart(probe_results)
        .mark_line(point=True)
        .encode(
            x=alt.X("rank:Q", scale=alt.Scale(type="log"), title="PCA rank (r)"),
            y=alt.Y("rmse:Q", scale=alt.Scale(type="log"), title="CV RMSE (cm)"),
            tooltip=[
                "rank:Q",
                alt.Tooltip("rmse:Q", format=".4f"),
                alt.Tooltip("r2:Q", format=".3f"),
            ],
        )
    )
    _ref_line = (
        alt
        .Chart(_ref_df)
        .mark_line(strokeDash=[4, 4], color="gray")
        .encode(
            x=alt.X("rank:Q", scale=alt.Scale(type="log")),
            y=alt.Y("rmse:Q", scale=alt.Scale(type="log")),
        )
    )
    _rmse_plot = (
        alt
        .layer(_ref_line, _rmse_chart)
        .properties(
            title="RMSE vs PCA rank (gray dashed = 1/r reference)",
            width=500,
            height=350,
        )
        .interactive()
    )

    _r2_chart = (
        alt
        .Chart(probe_results)
        .mark_line(point=True, color="steelblue")
        .encode(
            x=alt.X("rank:Q", scale=alt.Scale(type="log"), title="PCA rank (r)"),
            y=alt.Y("r2:Q", title="CV R^2"),
            tooltip=["rank:Q", alt.Tooltip("r2:Q", format=".3f")],
        )
        .properties(title="R^2 vs PCA rank", width=500, height=350)
        .interactive()
    )

    mo.vstack([
        mo.md("## Results"),
        probe_results,
        mo.hstack([_rmse_plot, _r2_chart]),
        mo.md(
            f"**Baseline RMSE (rank 1):** {probe_results['rmse'][0]:.4f} cm  \n"
            f"**Best RMSE (rank {probe_results.sort('rmse')['rank'][0]}):** {probe_results['rmse'].min():.4f} cm  \n"
            f"**Best R^2 (rank {probe_results.sort('r2', descending=True)['rank'][0]}):** {probe_results['r2'].max():.3f}"
        ),
    ])


if __name__ == "__main__":
    app.run()
