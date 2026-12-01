"""Make a figure of five ground-truth biorepo elytra length annotations, the last one on a spread-elytra specimen."""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from PIL import Image

ROOT_DPATH = pathlib.Path("/fs/ess/PAS2136/cain429/beetles/Subset-Exp")
RESULTS_DPATH = pathlib.Path("docs/experiments/014-include-spread-elytra/results")

SPREAD_RANK = 0
"""Which in-bounds spread-elytra annotation to show, 0 = widest gap. Bump it to swap in a different spread example."""

LENGTH_COLOR = "#ffd400"


def get_measurement(row, kind: str) -> np.ndarray | None:
    for m in row["measurements"]:
        if m["measurement_type"] == kind:
            return np.asarray(m["polyline"], dtype=np.float32).reshape(-1, 2)
    return None


def gap_frac(ms) -> float:
    """Share of the elytra width polyline taken up by the middle segment, i.e. the gap between spread elytra."""
    pts = np.asarray(
        [m["polyline"] for m in ms if m["measurement_type"] == "elytra_width"][0],
        dtype=np.float32,
    ).reshape(-1, 2)
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return float(segs[1] / segs.sum())


def main():
    df = pl.read_json("data/biorepo-formatted/annotations.json")

    width_n = pl.col("measurements").map_elements(
        lambda ms: max(
            [len(m["polyline"]) for m in ms if m["measurement_type"] == "elytra_width"]
            + [0]
        ),
        return_dtype=pl.Int64,
    )
    has_img = (
        pl
        .col("rel_individual_img_path")
        .map_elements(lambda p: (ROOT_DPATH / p).is_file(), return_dtype=pl.Boolean)
        .alias("has_img")
    )
    df = df.with_columns(width_n.alias("width_n"), has_img).filter(pl.col("has_img"))
    assert df.height > 0, f"No biorepo images found under '{ROOT_DPATH}'."

    simple = df.filter(pl.col("width_n") == 2).sample(n=4, seed=2, shuffle=True)

    # Prefer the spread examples with the largest gap, so the spread is obvious.
    cands = (
        df
        .filter(pl.col("width_n") == 4)
        .with_columns(
            pl
            .col("measurements")
            .map_elements(gap_frac, return_dtype=pl.Float64)
            .alias("gap_frac")
        )
        .sort("gap_frac", descending=True)
    )
    spread, rank = None, 0
    for cand in cands.iter_rows(named=True):
        pts = get_measurement(cand, "elytra_width")
        with Image.open(ROOT_DPATH / cand["rel_individual_img_path"]) as fd:
            w, h = fd.size
        # Some annotations have stray points far outside the crop; those are not useful illustrations.
        inside = (
            (pts[:, 0] >= 0).all()
            and (pts[:, 0] < w).all()
            and (pts[:, 1] >= 0).all()
            and (pts[:, 1] < h).all()
        )
        if not inside:
            continue
        if rank == SPREAD_RANK:
            spread = cand
            break
        rank += 1
    msg = f"Fewer than {SPREAD_RANK + 1} spread-elytra annotations lie fully inside their crop."
    assert spread is not None, msg

    rows = simple.to_dicts() + [spread]
    assert len(rows) == 5, f"Expected 5 rows, got {len(rows)}"

    fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), layout="constrained", dpi=200)
    for ax, row in zip(axes, rows):
        with Image.open(ROOT_DPATH / row["rel_individual_img_path"]) as fd:
            img = np.asarray(fd.convert("RGB"))
        ax.imshow(img)

        length = get_measurement(row, "elytra_length")
        width = get_measurement(row, "elytra_width")
        assert length is not None and width is not None, row["rel_individual_img_path"]

        kwargs = dict(lw=2.0, marker="o", ms=4, mec="black", mew=0.6)
        ax.plot(length[:, 0], length[:, 1], color=LENGTH_COLOR, **kwargs)

        label = "spread elytra" if len(width) == 4 else "closed elytra"
        ax.set_title(f"{row['scientific_name']}\n{label}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)

    handles = [
        plt.Line2D(
            [],
            [],
            color=LENGTH_COLOR,
            lw=2.0,
            marker="o",
            ms=4,
            mec="black",
            mew=0.6,
            label="elytra length",
        )
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncols=1, frameon=False, fontsize=9
    )

    out_fpath = RESULTS_DPATH / f"biorepo-ground-truth-length-spread{SPREAD_RANK}.png"
    out_fpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fpath, bbox_inches="tight")
    print(
        f"Wrote {out_fpath} ({spread['scientific_name']}, gap_frac={spread['gap_frac']:.2f})"
    )


main()
