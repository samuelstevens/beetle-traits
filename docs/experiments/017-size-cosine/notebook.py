import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


@app.cell
def _():
    import pathlib

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    return alt, mo, np, pathlib, pl


@app.cell
def _(mo):
    mo.md("""
    # Experiment 017: Pairwise cosine similarity vs body size distance

    If DINOv2 CLS embeddings encode body size, specimens close in size should have higher cosine similarity than specimens far apart in size. This test measures that relationship directly.

    **Method:** Compute all pairwise cosine similarities and size differences among labeled specimens. Bin pairs by |size_i - size_j| and plot mean similarity per bin. A monotone decreasing curve confirms metric structure; flat noise means size is not encoded as a distance-preserving structure even if a linear probe works.

    **Data:** 594 labeled BioRepo val specimens. Two embedding sources:
    - **ViT-S/14** (384-dim): from the 011 inference parquet, no shard reading needed.
    - **ViT-L/16** (1024-dim, layer 23): from saev shards at `/fs/scratch/PAS2136/cain429/saev-beetles/saev/shards/86d90ce6`.
    """)
    return


@app.cell
def _(pathlib, pl):
    LABELED_FPATH = pathlib.Path(
        "docs/experiments/011-round2-results/results/1ykzeqat.parquet"
    )
    assert LABELED_FPATH.exists(), f"Labeled parquet not found: '{LABELED_FPATH}'"
    labeled_df = pl.read_parquet(LABELED_FPATH).with_columns(
        pl.col("scientific_name").str.split(" ").list.first().alias("genus")
    )
    return (labeled_df,)


@app.cell
def _(mo):
    emb_source = mo.ui.dropdown(
        ["ViT-S/14 (384-dim, from parquet)", "ViT-L/16 (1024-dim, from shards)"],
        value="ViT-S/14 (384-dim, from parquet)",
        label="Embedding source",
    )
    size_col = mo.ui.dropdown(
        ["gt_width_cm", "gt_length_cm"], value="gt_width_cm", label="Size column"
    )
    n_bins = mo.ui.slider(10, 60, value=30, label="Bins")
    mo.hstack([emb_source, size_col, n_bins])
    return emb_source, n_bins, size_col


@app.cell
def _(emb_source, labeled_df, mo, np):
    import pathlib as _pathlib
    import re as _re
    from collections import defaultdict as _defaultdict

    _use_vit_l = "ViT-L" in emb_source.value

    if not _use_vit_l:
        embs = np.stack(labeled_df["cls_embedding"].to_list()).astype(np.float32)
        specimen_mask = np.ones(len(labeled_df), dtype=bool)
    else:
        _SHARDS_DPATH = _pathlib.Path(
            "/fs/scratch/PAS2136/cain429/saev-beetles/saev/shards/86d90ce6"
        )
        _CROPPED_DPATH = _pathlib.Path(
            "/fs/ess/PAS2136/CarabidImaging/Output-Merged/Cropped/cropped"
        )
        assert _SHARDS_DPATH.exists(), f"Shards not found: '{_SHARDS_DPATH}'"
        assert _CROPPED_DPATH.exists(), f"Cropped dir not found: '{_CROPPED_DPATH}'"

        def _extract_bid(name: str) -> str | None:
            m = _re.search(r"NEON\.BET\.\w+\.\d+", name)
            return m.group(0) if m else None

        _all_files = sorted(_CROPPED_DPATH.rglob("*.png"))
        _file_to_idx = {f: i for i, f in enumerate(_all_files)}
        _shard_dir_by_bid = {
            _extract_bid(d.name): d
            for d in sorted(_CROPPED_DPATH.iterdir())
            if _extract_bid(d.name)
        }

        # records: list of (row_idx_in_labeled_df, global_shard_idx)
        _records: list[tuple[int, int]] = []
        for _row_i, _row in enumerate(labeled_df.iter_rows(named=True)):
            _img_p = _pathlib.Path(_row["img_fpath"])
            _bid = _extract_bid(_img_p.parent.name)
            _sdir = _shard_dir_by_bid.get(_bid) if _bid else None
            if _sdir is None:
                continue
            _suffix = _img_p.stem.split("_")[-1]
            _cands = list(_sdir.glob(f"*_{_suffix}.png"))
            if not _cands:
                continue
            _gidx = _file_to_idx.get(_cands[0])
            if _gidx is None:
                continue
            _records.append((_row_i, _gidx))

        _EXAMPLES_PER_SHARD = 4669
        _SHARD_SHAPE = (4669, 2, 257, 1024)
        _n = len(_records)
        embs = np.zeros((_n, 1024), dtype=np.float32)

        _by_shard: dict[int, list[tuple[int, int]]] = _defaultdict(list)
        for _emb_i, (_, _gidx) in enumerate(_records):
            _si = _gidx // _EXAMPLES_PER_SHARD
            _off = _gidx % _EXAMPLES_PER_SHARD
            _by_shard[_si].append((_emb_i, _off))

        with mo.status.progress_bar(
            total=len(_by_shard), title="Loading ViT-L shards"
        ) as _bar:
            for _si, _grp in sorted(_by_shard.items()):
                _bin_path = _SHARDS_DPATH / f"acts{_si:06d}.bin"
                _arr = np.memmap(
                    _bin_path, dtype="float32", mode="r", shape=_SHARD_SHAPE
                )
                for _emb_i, _off in _grp:
                    embs[_emb_i] = _arr[
                        _off, 1, 0, :
                    ]  # layer index 1 = layer 23, CLS at token 0
                del _arr
                _bar.update()

        # specimen_mask aligns embs rows back to labeled_df rows
        _matched_rows = [r for r, _ in _records]
        specimen_mask = np.zeros(len(labeled_df), dtype=bool)
        specimen_mask[_matched_rows] = True

    return embs, specimen_mask


@app.cell
def _(embs, labeled_df, mo, n_bins, np, size_col, specimen_mask):
    import scipy.stats as _stats

    _sizes_all = labeled_df[size_col.value].to_numpy()
    # Keep specimens that are matched and have a valid size measurement
    _valid = specimen_mask & ~np.isnan(_sizes_all.astype(float))

    # When using ViT-L, embs rows correspond to matched rows only, not all of labeled_df.
    # For ViT-S, specimen_mask is all True so embs and labeled_df rows align directly.
    if specimen_mask.all():
        sizes_arr = _sizes_all[_valid].astype(np.float32)
        _embs_filt = embs[_valid]
    else:
        # embs rows = positions where specimen_mask is True; re-filter within those
        _matched_i = np.where(specimen_mask)[0]
        _valid_among_matched = ~np.isnan(_sizes_all[_matched_i].astype(float))
        sizes_arr = _sizes_all[_matched_i[_valid_among_matched]].astype(np.float32)
        _embs_filt = embs[_valid_among_matched]

    n_specimens = len(sizes_arr)

    # L2-normalize for cosine similarity
    _norms = np.linalg.norm(_embs_filt, axis=1, keepdims=True)
    _embs_norm = _embs_filt / np.maximum(_norms, 1e-8)

    with mo.status.spinner(
        title=f"Computing {n_specimens}x{n_specimens} cosine similarity matrix..."
    ):
        cos_sim = _embs_norm @ _embs_norm.T  # (n, n)

    size_diff_mat = np.abs(sizes_arr[:, None] - sizes_arr[None, :])  # (n, n)

    # Upper triangle only (exclude diagonal)
    _triu = np.triu_indices(n_specimens, k=1)
    pair_cos = cos_sim[_triu]
    pair_diff = size_diff_mat[_triu]

    r_spearman, p_spearman = _stats.spearmanr(pair_diff, pair_cos)

    # Bin by size difference
    _edges = np.linspace(pair_diff.min(), pair_diff.max(), n_bins.value + 1)
    _bin_i = np.digitize(pair_diff, _edges[1:-1])
    _centers = 0.5 * (_edges[:-1] + _edges[1:])

    _mean_cos = np.array([
        pair_cos[_bin_i == b].mean() if (_bin_i == b).any() else np.nan
        for b in range(n_bins.value)
    ])
    _std_cos = np.array([
        pair_cos[_bin_i == b].std() if (_bin_i == b).any() else np.nan
        for b in range(n_bins.value)
    ])
    _count = np.array([(_bin_i == b).sum() for b in range(n_bins.value)])

    import polars as _pl

    _ok = ~np.isnan(_mean_cos)
    bin_df = _pl.DataFrame({
        "size_diff": _centers[_ok].tolist(),
        "mean_cos_sim": _mean_cos[_ok].tolist(),
        "ci_lo": (_mean_cos[_ok] - _std_cos[_ok]).tolist(),
        "ci_hi": (_mean_cos[_ok] + _std_cos[_ok]).tolist(),
        "count": _count[_ok].tolist(),
    })

    return (
        bin_df,
        cos_sim,
        n_specimens,
        p_spearman,
        pair_cos,
        pair_diff,
        r_spearman,
        sizes_arr,
    )


@app.cell
def _(alt, bin_df, mo, n_specimens, p_spearman, r_spearman, size_col):
    _band = (
        alt
        .Chart(bin_df)
        .mark_area(opacity=0.2, color="steelblue")
        .encode(
            x=alt.X(
                "size_diff:Q", title=f"|{size_col.value}_i - {size_col.value}_j| (cm)"
            ),
            y=alt.Y("ci_lo:Q", title="Cosine similarity"),
            y2=alt.Y2("ci_hi:Q"),
        )
    )
    _line = (
        alt
        .Chart(bin_df)
        .mark_line(point=True, color="steelblue")
        .encode(
            x=alt.X("size_diff:Q"),
            y=alt.Y("mean_cos_sim:Q"),
            tooltip=[
                alt.Tooltip("size_diff:Q", format=".3f", title="Size diff (cm)"),
                alt.Tooltip("mean_cos_sim:Q", format=".4f", title="Mean cosine sim"),
                alt.Tooltip("count:Q", title="Pairs"),
            ],
        )
    )
    _chart = (
        alt
        .layer(_band, _line)
        .properties(
            title=f"Mean cosine similarity vs |{size_col.value} diff|  (n={n_specimens} specimens, Spearman r={r_spearman:.3f}, p={p_spearman:.2e})",
            width=700,
            height=350,
        )
        .interactive()
    )
    mo.vstack([
        mo.md(
            f"**Spearman r (pair size diff vs cosine sim):** {r_spearman:.4f} (p={p_spearman:.2e})  \n"
            "A negative r means larger size difference → lower cosine similarity.  \n"
            "Shaded band = ±1 std across pairs in each bin."
        ),
        _chart,
    ])


@app.cell
def _(cos_sim, mo, np, size_col, sizes_arr):
    import matplotlib.pyplot as _plt

    # Heatmap sorted by body size
    _order = np.argsort(sizes_arr)
    _sorted_cos = cos_sim[np.ix_(_order, _order)]
    _sorted_sizes = sizes_arr[_order]
    _n = len(_sorted_sizes)

    _fig, _axes = _plt.subplots(1, 2, figsize=(14, 6), dpi=110)

    _im = _axes[0].imshow(
        _sorted_cos, cmap="viridis", aspect="auto", vmin=0.5, vmax=1.0
    )
    _fig.colorbar(_im, ax=_axes[0], label="Cosine similarity", shrink=0.8)
    _axes[0].set_title(
        f"Cosine similarity matrix\n(rows/cols sorted by {size_col.value})"
    )
    _axes[0].set_xlabel(f"{size_col.value} (cm)")
    _axes[0].set_ylabel(f"{size_col.value} (cm)")

    _tick_pos = np.linspace(0, _n - 1, 6, dtype=int)
    _axes[0].set_xticks(_tick_pos)
    _axes[0].set_xticklabels([f"{_sorted_sizes[i]:.2f}" for i in _tick_pos], fontsize=7)
    _axes[0].set_yticks(_tick_pos)
    _axes[0].set_yticklabels([f"{_sorted_sizes[i]:.2f}" for i in _tick_pos], fontsize=7)

    # Mean cosine similarity as a function of diagonal offset (lag = size rank difference)
    _lags = np.arange(1, _n)
    _lag_means = np.array([
        np.mean([_sorted_cos[i, i + lag] for i in range(_n - lag)]) for lag in _lags
    ])
    _axes[1].plot(_lags, _lag_means, lw=1.2, color="steelblue")
    _axes[1].set_xlabel("Rank difference (specimens sorted by size)")
    _axes[1].set_ylabel("Mean cosine similarity")
    _axes[1].set_title("Mean cosine sim vs rank-distance in size-sorted order")

    _fig.tight_layout()
    mo.mpl.interactive(_fig)


if __name__ == "__main__":
    app.run()
