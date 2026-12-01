"""Paired per-beetle comparison of the BeetlePalooza-ablation arms.

Headline metric is percent length error, which normalizes out specimen size:

    pct = |pred_length_cm - gt_length_cm| / gt_length_cm * 100

`length_line_err_cm` from inference.py is already `|pred_len - gt_len|` in cm, so this is that column divided by `gt_length_cm`.

Every arm was evaluated on the identical 656-beetle val split, so rows join on `beetle_id` and the arms can be compared as paired samples rather than as independent groups. That matters: between-arm differences are ~8% while the aggregate metric wobbles 5-12% across validations within a single run, so an unpaired comparison has no power to resolve them.

Run after the inference sweep finishes:
    uv run python docs/experiments/020-beetlepalooza-ablation/analyze.py
"""

import itertools
import pathlib

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

RESULTS_DPATH = pathlib.Path("docs/experiments/020-beetlepalooza-ablation/results")
ARMS = {
    "bp-000": "bp-000_5q18p4fr.parquet",
    "bp-050": "bp-050_fi5tlma6.parquet",
    "bp-100": "bp-100_e6nrrdws.parquet",
    # Not an ablation arm: exp-014 ViT-B, 60k steps, and it predates the split fix, so it may
    # have trained on some of the two-tray-species beetles now in val. Included for reference
    # only; do not read its contrasts as part of the BeetlePalooza comparison.
    "exp014-vitb": "exp014-vitb_zl0jp66x.parquet",
}
# Width gets no BeetlePalooza supervision at all, so its spread across arms is a
# noise floor for a channel the treatment cannot affect.
METRICS = {
    "length": ("length_line_err_cm", "gt_length_cm"),
    "width": ("width_line_err_cm", "gt_width_cm"),
}


def load(arm: str, fname: str) -> pl.DataFrame:
    fpath = RESULTS_DPATH / fname
    msg = f"Missing '{fpath}'. Run the inference sweep first."
    assert fpath.exists(), msg
    cols = ["beetle_id", "scientific_name", "mean_entropy"]
    cols += [c for pair in METRICS.values() for c in pair]
    return (
        pl
        .read_parquet(fpath, columns=cols)
        .with_columns(
            *[
                (pl.col(err) / pl.col(gt) * 100).alias(f"{name}_pct")
                for name, (err, gt) in METRICS.items()
            ],
            pl.col("scientific_name").str.split(" ").list.first().alias("genus"),
            pl.lit(arm).alias("arm"),
        )
        .unique("beetle_id")
    )


def main() -> None:
    dfs = {arm: load(arm, fname) for arm, fname in ARMS.items()}
    for arm, df in dfs.items():
        print(f"{arm}: {df.height} rows")

    common = sorted(set.intersection(*[set(df["beetle_id"]) for df in dfs.values()]))
    print(f"\ncommon beetles across all arms: {len(common)}")

    joined = None
    for arm, df in dfs.items():
        sub = df.filter(pl.col("beetle_id").is_in(common)).sort("beetle_id")
        sub = sub.select(
            "beetle_id", "genus", "mean_entropy", *[f"{m}_pct" for m in METRICS]
        ).rename({f"{m}_pct": f"{m}_{arm}" for m in METRICS})
        joined = (
            sub
            if joined is None
            else joined.join(sub.drop("genus", "mean_entropy"), on="beetle_id")
        )

    for metric in METRICS:
        print(f"\n{'=' * 78}\n{metric.upper()} PERCENT ERROR\n{'=' * 78}")
        for arm in ARMS:
            v = joined[f"{metric}_{arm}"].to_numpy()
            v = v[np.isfinite(v)]
            print(
                f"  {arm}: n={len(v):4d} mean={v.mean():6.3f}% median={np.median(v):6.3f}% "
                f"p90={np.quantile(v, 0.9):6.3f}% <0.3%={100 * (v < 0.3).mean():4.1f}%"
            )

        print("  pairwise (paired, same specimens):")
        for a, b in itertools.combinations(ARMS, 2):
            x = joined[f"{metric}_{a}"].to_numpy()
            y = joined[f"{metric}_{b}"].to_numpy()
            m = np.isfinite(x) & np.isfinite(y)
            x, y = x[m], y[m]
            d = x - y
            # Paired Wilcoxon on per-specimen differences; median delta is the effect size.
            p = wilcoxon(x, y).pvalue
            print(
                f"    {a} vs {b}: median delta={np.median(d):+7.4f}pp  mean delta={d.mean():+7.4f}pp  "
                f"{a} better on {100 * (x < y).mean():4.1f}%  wilcoxon p={p:.4f}"
            )

    print(
        f"\n{'=' * 78}\nPER-GENUS LENGTH PERCENT ERROR (genera with >=10 val beetles)\n{'=' * 78}"
    )
    g = (
        joined
        .group_by("genus")
        .agg(
            pl.len().alias("n"),
            *[pl.col(f"length_{arm}").median().round(3).alias(arm) for arm in ARMS],
        )
        .filter(pl.col("n") >= 10)
        .sort("n", descending=True)
    )
    pl.Config.set_tbl_rows(40)
    print(g)


if __name__ == "__main__":
    main()
