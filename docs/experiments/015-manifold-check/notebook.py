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
    # Experiment 015: Manifold check — does body size live in the DINOv2 backbone?

    Phase 1 gate before any SAE work. Take CLS embeddings (ViT-S/14, 384-dim) from the DINOv2 backbone, reduce to 2D/3D with PCA or UMAP, color by measured specimen size. A smooth gradient or curve means the premise holds. Random scatter means the backbone does not encode size — itself a publishable negative.

    **Data:** 594 labeled BioRepo val specimens from run `1ykzeqat`. Size range: 0.11--1.32 cm width.
    **Embedding:** CLS token — appropriate for whole-body traits like size. Patch tokens at keypoint locations would give a different manifold and are a follow-up if CLS is ambiguous.
    """)
    return


@app.cell
def _(pathlib, pl):
    LABELED_FPATH = pathlib.Path(
        "docs/experiments/011-round2-results/results/1ykzeqat.parquet"
    )
    UNLABELED_FPATH = pathlib.Path(
        "docs/experiments/012-make-unlabeled/results/1ykzeqat_deduped.parquet"
    )
    assert LABELED_FPATH.exists(), f"Labeled results not found: '{LABELED_FPATH}'"
    assert UNLABELED_FPATH.exists(), f"Unlabeled results not found: '{UNLABELED_FPATH}'"
    labeled_df = pl.read_parquet(LABELED_FPATH).with_columns(
        pl.col("scientific_name").str.split(" ").list.first().alias("genus")
    )
    unlabeled_df = pl.read_parquet(UNLABELED_FPATH)
    return labeled_df, unlabeled_df


@app.cell
def _(mo):
    reduction = mo.ui.dropdown(["PCA", "UMAP"], value="PCA", label="Reduction")
    n_components = mo.ui.dropdown(["2", "3"], value="2", label="Components")
    color_by = mo.ui.dropdown(
        ["gt_width_cm", "gt_length_cm", "genus", "scientific_name"],
        value="gt_width_cm",
        label="Color by",
    )
    include_unlabeled = mo.ui.switch(
        value=False, label="Include unlabeled background (downsampled to 10k)"
    )
    mo.hstack([reduction, n_components, color_by, include_unlabeled])
    return color_by, include_unlabeled, n_components, reduction


@app.cell
def _(include_unlabeled, labeled_df, n_components, np, reduction, unlabeled_df):
    import umap as _umap_mod
    from sklearn.decomposition import PCA

    _n = int(n_components.value)
    labeled_emb = np.stack(labeled_df["cls_embedding"].to_list()).astype(np.float32)
    n_labeled = len(labeled_emb)

    if include_unlabeled.value:
        unlabeled_emb = np.stack(unlabeled_df["cls_embedding"].to_list()).astype(
            np.float32
        )
        fit_emb = np.concatenate([labeled_emb, unlabeled_emb], axis=0)
    else:
        fit_emb = labeled_emb

    if reduction.value == "PCA":
        _reducer = PCA(n_components=_n, random_state=0)
    else:
        _reducer = _umap_mod.UMAP(n_components=_n, random_state=0, n_jobs=4)

    coords = _reducer.fit_transform(fit_emb)
    explained_var = getattr(_reducer, "explained_variance_ratio_", None)
    labeled_coords = coords[:n_labeled]
    bg_coords = coords[n_labeled:] if include_unlabeled.value else None
    return bg_coords, explained_var, labeled_coords, n_labeled


@app.cell
def _(
    bg_coords,
    color_by,
    include_unlabeled,
    labeled_coords,
    labeled_df,
    mo,
    n_components,
    np,
    reduction,
):
    import matplotlib as _mpl
    import matplotlib.pyplot as plt
    import scipy.stats as _stats

    _is_3d = n_components.value == "3"
    _is_cat = color_by.value in ("genus", "scientific_name")
    _dim = reduction.value

    _fig = plt.figure(figsize=(10, 7), dpi=110)
    _ax = _fig.add_subplot(111, projection="3d" if _is_3d else None)

    # background (downsampled to 10k to avoid Altair/memory issues)
    if include_unlabeled.value and bg_coords is not None:
        _bg = bg_coords
        if len(_bg) > 10_000:
            _rng = np.random.default_rng(0)
            _bg = _bg[_rng.choice(len(_bg), 10_000, replace=False)]
        _xyz = (_bg[:, 0], _bg[:, 1]) + ((_bg[:, 2],) if _is_3d else ())
        _ax.scatter(*_xyz, c="gray", s=2, alpha=0.06, rasterized=True)

    # labeled points
    _xyz = (labeled_coords[:, 0], labeled_coords[:, 1]) + (
        (labeled_coords[:, 2],) if _is_3d else ()
    )
    if _is_cat:
        _cats = labeled_df[color_by.value].to_list()
        _unique = sorted(set(_cats))
        _cmap = _mpl.colormaps["tab20"].resampled(len(_unique))
        _cat_i = {c: i for i, c in enumerate(_unique)}
        _colors = [_cmap(_cat_i[c]) for c in _cats]
        _ax.scatter(*_xyz, c=_colors, s=25, alpha=0.75)
        if color_by.value == "genus":
            _handles = [
                plt.Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=_cmap(i),
                    markersize=6,
                )
                for i in range(len(_unique))
            ]
            _ax.legend(_handles, _unique, fontsize=6, ncol=2, loc="upper right")
        _title = f"{_dim} of DINOv2 CLS, colored by {color_by.value}"
    else:
        _vals = labeled_df[color_by.value].to_numpy()
        _sc = _ax.scatter(*_xyz, c=_vals, cmap="viridis", s=25, alpha=0.85)
        _fig.colorbar(_sc, ax=_ax, label=color_by.value, shrink=0.7)
        _r1, _p1 = _stats.spearmanr(labeled_coords[:, 0], _vals)
        _r2, _p2 = _stats.spearmanr(labeled_coords[:, 1], _vals)
        _title = f"{_dim} of DINOv2 CLS, colored by {color_by.value} | dim1 r={_r1:.3f} (p={_p1:.2e}), dim2 r={_r2:.3f}"

    _ax.set_xlabel(f"{_dim} 1")
    _ax.set_ylabel(f"{_dim} 2")
    if _is_3d:
        _ax.set_zlabel(f"{_dim} 3")
    _ax.set_title(_title, fontsize=9)
    _fig.tight_layout()
    mo.mpl.interactive(_fig)


@app.cell
def _(color_by, labeled_coords, labeled_df, mo, pl, reduction):
    # 1D view: only meaningful for continuous size columns
    if color_by.value not in ("genus", "scientific_name"):
        import altair as _alt
        import scipy.stats as _stats2

        _vals = labeled_df[color_by.value].to_numpy()
        _r, _p = _stats2.spearmanr(labeled_coords[:, 0], _vals)
        _df = pl.DataFrame({
            "dim1": labeled_coords[:, 0],
            color_by.value: _vals,
            "scientific_name": labeled_df["scientific_name"].to_list(),
        })
        _scatter = (
            _alt
            .Chart(_df)
            .mark_circle(size=30, opacity=0.6)
            .encode(
                x=_alt.X("dim1:Q", title=f"{reduction.value} 1"),
                y=_alt.Y(f"{color_by.value}:Q", title=color_by.value),
                tooltip=[
                    "scientific_name:N",
                    _alt.Tooltip(f"{color_by.value}:Q", format=".3f"),
                ],
            )
            .properties(
                title=f"1D view: {reduction.value} 1 vs {color_by.value}",
                width=700,
                height=300,
            )
            .interactive()
        )
        mo.vstack([
            mo.md(
                f"### {reduction.value} dim 1 vs {color_by.value}: Spearman r = {_r:.3f}, p = {_p:.2e}"
            ),
            _scatter,
        ])


@app.cell
def _(explained_var, mo, n_components, reduction):
    if reduction.value == "PCA" and explained_var is not None:
        import altair as _alt
        import polars as _pl

        _n = int(n_components.value)
        _df = _pl.DataFrame({
            "component": [f"PC{i + 1}" for i in range(_n)],
            "explained_variance_ratio": explained_var[:_n],
        })
        _bar = (
            _alt
            .Chart(_df)
            .mark_bar()
            .encode(
                x=_alt.X("component:N", sort=None, title="Component"),
                y=_alt.Y(
                    "explained_variance_ratio:Q", title="Explained variance ratio"
                ),
                tooltip=[_alt.Tooltip("explained_variance_ratio:Q", format=".3f")],
            )
            .properties(title="PCA explained variance", width=300, height=200)
        )
        mo.vstack([mo.md("### PCA explained variance"), _bar])


@app.cell
def _(alt, labeled_df, mo, np, pl):
    import matplotlib.pyplot as _plt
    import scipy.stats as _stats
    from sklearn.decomposition import PCA as _PCA

    # Discoderus robustus: most-sampled species (79 specimens, same as top genus)
    _sub = labeled_df.filter(pl.col("scientific_name") == "Discoderus robustus")
    _emb = np.stack(_sub["cls_embedding"].to_list()).astype(np.float32)
    _pca = _PCA(n_components=2, random_state=0)
    _coords = _pca.fit_transform(_emb)
    _vals = _sub["gt_width_cm"].to_numpy()

    _r1, _p1 = _stats.spearmanr(_coords[:, 0], _vals)
    _r2, _p2 = _stats.spearmanr(_coords[:, 1], _vals)

    _fig, _axes = _plt.subplots(1, 2, figsize=(12, 5), dpi=110)

    # 2D scatter colored by width
    _sc = _axes[0].scatter(
        _coords[:, 0], _coords[:, 1], c=_vals, cmap="viridis", s=40, alpha=0.85
    )
    _fig.colorbar(_sc, ax=_axes[0], label="gt_width_cm", shrink=0.8)
    _axes[0].set_xlabel(f"PC1 (r={_r1:.3f})")
    _axes[0].set_ylabel(f"PC2 (r={_r2:.3f})")
    _axes[0].set_title("PCA of Discoderus robustus (n=79), colored by width")

    # PC1 vs size
    _axes[1].scatter(_coords[:, 0], _vals, c=_vals, cmap="viridis", s=35, alpha=0.75)
    _axes[1].set_xlabel("PC1")
    _axes[1].set_ylabel("gt_width_cm")
    _axes[1].set_title(f"PC1 vs width | Spearman r={_r1:.3f} (p={_p1:.2e})")

    _fig.tight_layout()

    # interactive altair table for hover inspection
    _plot_df = pl.DataFrame({
        "PC1": _coords[:, 0],
        "PC2": _coords[:, 1],
        "gt_width_cm": _vals,
        "beetle_id": _sub["beetle_id"].to_list(),
    })
    _hover = (
        alt
        .Chart(_plot_df)
        .mark_circle(size=50, opacity=0.85)
        .encode(
            x=alt.X("PC1:Q"),
            y=alt.Y("PC2:Q"),
            color=alt.Color("gt_width_cm:Q", scale=alt.Scale(scheme="viridis")),
            tooltip=["beetle_id:N", alt.Tooltip("gt_width_cm:Q", format=".3f")],
        )
        .properties(
            title="Discoderus robustus PCA (hover for beetle_id)", width=500, height=400
        )
        .interactive()
    )

    mo.vstack([
        mo.md(
            f"## Within-species manifold: *Discoderus robustus* (n={len(_sub)})\n\nDoes size still order points within a single species, or does the gradient only appear across species?"
        ),
        mo.mpl.interactive(_fig),
        _hover,
    ])


if __name__ == "__main__":
    app.run()
