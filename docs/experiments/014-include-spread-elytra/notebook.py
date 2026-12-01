import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


@app.cell
def _():

    import matplotlib.pyplot as plt
    import polars as pl
    return pl, plt


@app.cell
def _(pl):
    import marimo as mo

    df = pl.read_parquet(
        "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp014/zl0jp66x.parquet"
    )
    return df, mo


@app.cell
def _(df):
    df
    return


@app.cell
def _(df, mo):
    _species = df.get_column("scientific_name").unique().sort().to_list()
    species_picker = mo.ui.dropdown(_species, value=_species[0], label="Species")
    species_picker
    return (species_picker,)


@app.cell
def _(df, mo, pl, plt, species_picker):
    def _():
        import numpy as np
        from PIL import Image

        _species_df = df.filter(pl.col("scientific_name") == species_picker.value)
        _sample_df = _species_df.sample(n=min(20, len(_species_df)), seed=0)
        _n = len(_sample_df)
        _ncols = 4
        _nrows = (_n + _ncols - 1) // _ncols
        _fig, _axes = plt.subplots(
            _nrows,
            _ncols,
            figsize=(4 * _ncols, 4 * _nrows),
            layout="constrained",
            dpi=90,
        )
        _axes_flat = np.asarray(_axes).ravel()
        for _ax in _axes_flat[_n:]:
            _ax.set_visible(False)

        for _ax, _row in zip(_axes_flat, _sample_df.iter_rows(named=True)):
            with Image.open(_row["img_fpath"]) as _fd:
                _img = np.asarray(_fd.convert("RGB"))
            _ax.imshow(_img)

            _pred = np.asarray(_row["pred_coords_px"], dtype=np.float32).reshape(
                2, 2, 2
            )
            for _line_i, _col in enumerate(["lime", "yellow"]):
                (_x0, _y0), (_x1, _y1) = _pred[_line_i]
                _ax.plot(
                    [_x0, _x1],
                    [_y0, _y1],
                    color=_col,
                    linewidth=1.8,
                    linestyle="--",
                    marker="x",
                    markersize=5,
                )

            _ax.set_title(_row["beetle_id"] or "", fontsize=7)
            _ax.set_xticks([])
            _ax.set_yticks([])
            _ax.spines[:].set_visible(False)

        _fig.suptitle(
            f"{species_picker.value} -- lime=width pred, yellow=length pred",
            fontsize=10,
        )
        return mo.mpl.interactive(_fig)

    _()
    return


@app.cell
def _(df, mo, pl, plt, species_picker):
    def _():
        import numpy as np
        from PIL import Image

        _target_size = 256
        _species_df = df.filter(pl.col("scientific_name") == species_picker.value)
        _sample_df = _species_df.sample(n=min(20, len(_species_df)), seed=0)
        _n = len(_sample_df)
        _ncols = 4
        _nrows = (_n + _ncols - 1) // _ncols
        _fig, _axes = plt.subplots(
            _nrows,
            _ncols,
            figsize=(4 * _ncols, 4 * _nrows),
            layout="constrained",
            dpi=90,
        )
        _axes_flat = np.asarray(_axes).ravel()
        for _ax in _axes_flat[_n:]:
            _ax.set_visible(False)

        for _ax, _row in zip(_axes_flat, _sample_df.iter_rows(named=True)):
            with Image.open(_row["img_fpath"]) as _fd:
                _orig_w, _orig_h = _fd.size
                _img = np.asarray(
                    _fd.convert("RGB").resize(
                        (_target_size, _target_size), Image.Resampling.BILINEAR
                    )
                )
            _ax.imshow(_img)

            _pred = np.asarray(_row["pred_coords_px"], dtype=np.float32).reshape(
                2, 2, 2
            )
            _sx = _target_size / _orig_w
            _sy = _target_size / _orig_h
            for _line_i, _col in enumerate(["lime", "yellow"]):
                (_x0, _y0), (_x1, _y1) = _pred[_line_i]
                _ax.plot(
                    [_x0 * _sx, _x1 * _sx],
                    [_y0 * _sy, _y1 * _sy],
                    color=_col,
                    linewidth=1.8,
                    linestyle="--",
                    marker="x",
                    markersize=5,
                )

            _ax.set_title(_row["beetle_id"] or "", fontsize=7)
            _ax.set_xticks([])
            _ax.set_yticks([])
            _ax.spines[:].set_visible(False)

        _fig.suptitle(
            f"{species_picker.value} @ {_target_size}x{_target_size} -- lime=width pred, yellow=length pred",
            fontsize=10,
        )
        return mo.mpl.interactive(_fig)

    _()
    return


@app.cell
def _(df, mo, pl, plt):
    def _():
        _genus_df = (
            df
            .with_columns(
                pl.col("scientific_name").str.split(" ").list.first().alias("genus")
            )
            .group_by("genus")
            .agg(pl.col("pred_length_cm").alias("lengths"))
            .sort("genus")
        )
        _genera = _genus_df["genus"].to_list()
        _data = [
            _genus_df.filter(pl.col("genus") == g)["lengths"][0].to_list()
            for g in _genera
        ]
        _fig, _ax = plt.subplots(
            figsize=(max(8, len(_genera) * 0.4), 5), layout="constrained", dpi=90
        )
        _ax.boxplot(_data, tick_labels=_genera)
        _ax.set_xlabel("Genus")
        _ax.set_ylabel("Predicted elytra length (cm)")
        _ax.set_title("Elytra length by genus")
        _ax.tick_params(axis="x", rotation=90, labelsize=7)
        return mo.mpl.interactive(_fig)

    _()
    return


@app.cell
def _(df, mo, pl):
    _genera_list = (
        df
        .with_columns(
            pl.col("scientific_name").str.split(" ").list.first().alias("genus")
        )
        .get_column("genus")
        .unique()
        .sort()
        .to_list()
    )
    genus_picker = mo.ui.dropdown(_genera_list, value=_genera_list[0], label="Genus")
    genus_picker
    return (genus_picker,)


@app.cell
def _(df, genus_picker, mo, pl, plt):
    def _():
        _species_df = (
            df
            .with_columns(
                pl.col("scientific_name").str.split(" ").list.first().alias("genus")
            )
            .filter(pl.col("genus") == genus_picker.value)
            .group_by("scientific_name")
            .agg(pl.col("pred_length_cm").alias("lengths"))
            .sort("scientific_name")
        )
        _species = _species_df["scientific_name"].to_list()
        _data = [
            _species_df.filter(pl.col("scientific_name") == s)["lengths"][0].to_list()
            for s in _species
        ]
        _fig, _ax = plt.subplots(
            figsize=(max(6, len(_species) * 0.6), 5), layout="constrained", dpi=90
        )
        _ax.boxplot(_data, tick_labels=_species)
        _ax.set_xlabel("Species")
        _ax.set_ylabel("Predicted elytra length (cm)")
        _ax.set_title(f"Elytra length by species — {genus_picker.value}")
        _ax.tick_params(axis="x", rotation=45, labelsize=8)
        for _lbl in _ax.get_xticklabels():
            _lbl.set_ha("right")
        return mo.mpl.interactive(_fig)

    _()
    return


if __name__ == "__main__":
    app.run()
