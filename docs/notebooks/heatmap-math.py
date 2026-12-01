import marimo

__generated_with = "0.19.6"
app = marimo.App(width="full")


@app.cell
def _():
    import equinox as eqx
    import jax
    import jax.nn as jnn
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    import btx.objectives.heatmap as hm

    return eqx, hm, jax, jnn, jnp, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Heatmap math, from scratch

    Everything the heatmap head does, on toy data you can read off the screen.

    Each section writes the math out by hand, then **asserts** that the hand-written version equals what `btx.objectives.heatmap` actually computes. If an assert ever fires, the notebook is wrong (or the library changed) -- not the other way around.

    Two configs run side by side:

    - **tiny**: `32 x 32` image, `8 x 8` heatmap. Small enough to print every number.
    - **real**: `256 x 256` image, `64 x 64` heatmap. What actually trains.

    Both use downsample `s = 4`, so the tiny grid is a faithful scale model.

    | section | what it covers | code |
    |---|---|---|
    | 1 | UDP coordinate encoding | `image_to_heatmap_udp` |
    | 2 | Gaussian target construction | `_gaussian_targets`, `make_targets` |
    | 3 | Spatial softmax cross-entropy | `_channel_ce_loss` |
    | 4 | Why the loss floor is not zero | -- |
    | 5 | Permutation invariance + masking | `heatmap_ce_loss` |
    | 6 | Spatial soft-argmax decoding | `_softargmax_points`, `heatmaps_to_coords` |
    | 7 | Entropy as uncertainty | `get_diagnostics` |
    | 8 | The deconv block decoder | `btx.modeling.heatmap.Model` |
    | 9 | Sandbox -- turn the knobs | -- |
    """)
    return


@app.cell
def _(hm, mo):
    cfg_tiny = hm.Config(image_size=32, heatmap_size=8, sigma=1.0)
    cfg_real = hm.Config(image_size=256, heatmap_size=64, sigma=1.0)

    mo.md(f"""
    | | image | heatmap | downsample `s` | sigma | grid cells |
    |---|---|---|---|---|---|
    | tiny | {cfg_tiny.image_size} | {cfg_tiny.heatmap_size} | {cfg_tiny.downsample} | {cfg_tiny.sigma} | {cfg_tiny.heatmap_size**2} |
    | real | {cfg_real.image_size} | {cfg_real.heatmap_size} | {cfg_real.downsample} | {cfg_real.sigma} | {cfg_real.heatmap_size**2} |

    Note `sigma` is in *heatmap* pixels. At `s = 4`, `sigma = 1.0` is a blob whose one-standard-deviation radius covers 4 image pixels.
    """)
    return cfg_real, cfg_tiny


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. UDP coordinate encoding

    A keypoint lives at a continuous image coordinate. The heatmap is a coarse grid. The map between them is

    $$h = \frac{p + 0.5}{s} - 0.5 \qquad p = (h + 0.5)\,s - 0.5$$

    This is **UDP** (Unbiased Data Processing). The half-pixel shifts exist because a "coordinate" of an integer pixel index means the pixel's *center*, and one heatmap cell covers `s` image pixels whose collective center is offset from the first pixel's center.

    The naive alternative $h = p / s$ is what most implementations do and it is biased: it maps the image center to the wrong place.
    """)
    return


@app.cell
def _(cfg_tiny, hm, jnp, mo, np):
    def _fmt(name, p_xy):
        p = jnp.asarray(p_xy, dtype=jnp.float32)
        h_udp = hm.image_to_heatmap_udp(p, cfg=cfg_tiny)
        h_naive = p / cfg_tiny.downsample
        back = hm.heatmap_to_image_udp(h_udp, cfg=cfg_tiny)
        return f"| {name} | ({p[0]:.1f}, {p[1]:.1f}) | ({h_udp[0]:.3f}, {h_udp[1]:.3f}) | ({h_naive[0]:.3f}, {h_naive[1]:.3f}) | ({back[0]:.1f}, {back[1]:.1f}) |"

    # Round trip is exact for arbitrary points, not just the nice ones below.
    _pts = jnp.asarray(np.random.default_rng(0).uniform(0, 32, (50, 2)), jnp.float32)
    _rt = hm.heatmap_to_image_udp(
        hm.image_to_heatmap_udp(_pts, cfg=cfg_tiny), cfg=cfg_tiny
    )
    assert jnp.allclose(_rt, _pts, atol=1e-4), "UDP round trip is not the identity"

    mo.md(f"""
    Tiny config, `s = 4`. Grid center of an 8x8 heatmap is `(3.5, 3.5)`; image center of a 32x32 image is `(15.5, 15.5)`.

    | point | image `(x, y)` | UDP heatmap | naive `p/s` | back to image |
    |---|---|---|---|---|
    {_fmt("top-left pixel center", (0.0, 0.0))}
    {_fmt("image center", (15.5, 15.5))}
    {_fmt("bottom-right pixel", (31.0, 31.0))}
    {_fmt("arbitrary", (13.2, 7.9))}

    Read the second row: UDP sends the image center to the heatmap center exactly. Naive division sends it to `3.875`, off by `0.375` heatmap cells = **1.5 image pixels of systematic bias**, in the same direction for every keypoint. That is the entire reason UDP is worth a sentence in the paper.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Gaussian target construction

    The target for one endpoint is an unnormalized Gaussian bump on the grid, centered at the UDP heatmap coordinate:

    $$t_{ij} = \exp\left(-\frac{(j - h_x)^2 + (i - h_y)^2}{2\sigma^2}\right)$$

    Note it is **unnormalized** -- the peak value is exactly 1.0 when the center lands on a grid cell, less when it falls between cells. Normalization happens later, inside the loss.

    Move the sliders and watch the grid.
    """)
    return


@app.cell
def _(mo):
    hx = mo.ui.slider(0.0, 7.0, step=0.1, value=3.0, label="center hx")
    hy = mo.ui.slider(0.0, 7.0, step=0.1, value=4.0, label="center hy")
    sig = mo.ui.slider(0.3, 3.0, step=0.1, value=1.0, label="sigma")
    mo.hstack([hx, hy, sig])
    return hx, hy, sig


@app.cell
def _(cfg_tiny, hm, hx, hy, jnp, mo, np, sig):
    def make_gaussian(center_xy, *, size: int, sigma: float):
        """The target formula, written out. Returns an unnormalized [size, size] bump."""
        x = jnp.arange(size, dtype=jnp.float32)[None, :]
        y = jnp.arange(size, dtype=jnp.float32)[:, None]
        dist2 = (x - center_xy[0]) ** 2 + (y - center_xy[1]) ** 2
        return jnp.exp(-dist2 / (2.0 * sigma**2))

    def make_logits(center_xy, *, size: int, sigma: float):
        """Logits whose spatial softmax is exactly a discrete Gaussian of width `sigma`.

        This is just `log(make_gaussian(...))`. Used for every *prediction* below so that
        "predicted sigma" means precisely what it says and entropies are checkable.
        """
        x = jnp.arange(size, dtype=jnp.float32)[None, :]
        y = jnp.arange(size, dtype=jnp.float32)[:, None]
        dist2 = (x - center_xy[0]) ** 2 + (y - center_xy[1]) ** 2
        return -dist2 / (2.0 * sigma**2)

    center = jnp.asarray([hx.value, hy.value], jnp.float32)
    cfg_sig = hm.Config(image_size=32, heatmap_size=8, sigma=sig.value)
    tgt_tiny = make_gaussian(center, size=cfg_sig.heatmap_size, sigma=cfg_sig.sigma)

    _lib = hm._gaussian_targets(center[None, :], cfg=cfg_sig)[0]
    assert jnp.allclose(tgt_tiny, _lib, atol=1e-6), (
        "hand-written Gaussian != _gaussian_targets"
    )

    prob_tiny = tgt_tiny / jnp.sum(tgt_tiny)
    _raw = np.array2string(
        np.asarray(tgt_tiny), precision=3, suppress_small=True, max_line_width=200
    )
    _prb = np.array2string(
        np.asarray(prob_tiny), precision=3, suppress_small=True, max_line_width=200
    )

    mo.md(f"""
    Center `({hx.value:.1f}, {hy.value:.1f})` in heatmap space = image space `({hm.heatmap_to_image_udp(center, cfg=cfg_sig)[0]:.1f}, {hm.heatmap_to_image_udp(center, cfg=cfg_sig)[1]:.1f})`. Rows are `y`, columns are `x`.

    **Unnormalized target** (peak {float(tgt_tiny.max()):.3f}, sum {float(tgt_tiny.sum()):.3f}):
    ```
    {_raw}
    ```

    **Normalized to a probability distribution** (sum {float(prob_tiny.sum()):.3f}) -- this is what the loss compares against:
    ```
    {_prb}
    ```

    The peak drops below 1.0 whenever the center falls between grid cells. That is the sub-pixel information the network has to learn to reproduce; a hard one-hot target would throw it away.
    """)
    return center, make_gaussian, make_logits, prob_tiny, tgt_tiny


@app.cell
def _(cfg_real, hm, jnp, make_gaussian, np, plt, tgt_tiny):
    def _fig_targets():
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        axes[0].imshow(np.asarray(tgt_tiny), cmap="magma", interpolation="nearest")
        axes[0].set_title("tiny: 8x8")
        big = make_gaussian(
            jnp.asarray([26.4, 37.1], jnp.float32),
            size=cfg_real.heatmap_size,
            sigma=cfg_real.sigma,
        )
        axes[1].imshow(np.asarray(big), cmap="magma", interpolation="nearest")
        axes[1].set_title(f"real: 64x64, sigma={cfg_real.sigma}")
        for ax in axes:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
        fig.suptitle("same formula, two scales")
        fig.tight_layout()
        return fig

    _fig_targets()
    return


@app.cell
def _(cfg_real, hm, jnp, mo):
    _pts_l22 = jnp.asarray(
        [[[40.0, 100.0], [180.0, 120.0]], [[60.0, 30.0], [200.0, 210.0]]], jnp.float32
    )
    tgt_real = hm.make_targets(_pts_l22, cfg=cfg_real)

    mo.md(f"""
    `make_targets` does all four endpoints at once. It takes `[2, 2, 2]` = `[line, endpoint, (x, y)]` in **image** space, flattens to 4 points, UDP-encodes them, and renders four bumps:

    ```
    make_targets({tuple(_pts_l22.shape)}) -> {tuple(tgt_real.shape)}
    ```

    Channel order is fixed and load-bearing: `{hm.CHANNEL_NAMES}`. Channels 0-1 are the two ends of the width line, 2-3 the two ends of the length line.
    """)
    return (tgt_real,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Spatial softmax cross-entropy

    This is the loss that actually trains (`heatmap_ce_loss`), **not** MSE. The MSE variant `heatmap_loss` exists in the file but nothing calls it.

    For one channel:

    1. Normalize the target to a distribution over the `H*W` cells: $t = \tilde{t} / \sum \tilde{t}$
    2. Flatten the predicted logits and take `log_softmax` over all `H*W` cells at once -- one softmax over the whole map, not per-row
    3. $\mathcal{L} = -\sum_k t_k \log p_k$

    So the network is being asked to output a *distribution* whose shape matches the Gaussian, and the entire map competes for probability mass. Push one cell up and every other cell goes down. That coupling is what MSE lacks.
    """)
    return


@app.cell
def _(cfg_tiny, hm, jnn, jnp, mo, prob_tiny, tgt_tiny):
    def ce_manual(pred_hw, tgt_hw, *, cfg):
        """Spatial softmax cross-entropy, written out."""
        t = tgt_hw / jnp.maximum(jnp.sum(tgt_hw), cfg.eps)
        logp = jnn.log_softmax(jnp.reshape(pred_hw, (-1,)), axis=0)
        return -jnp.sum(jnp.reshape(t, (-1,)) * logp)

    # Three predictions of increasing quality against the same target.
    pred_flat = jnp.zeros((8, 8), jnp.float32)
    pred_ok = 4.0 * tgt_tiny
    pred_perfect = jnp.log(jnp.maximum(prob_tiny, cfg_tiny.eps))

    _rows = []
    for _name, _p in [
        ("uniform (all logits 0)", pred_flat),
        ("roughly right", pred_ok),
        ("exactly the target", pred_perfect),
    ]:
        _mine = ce_manual(_p, tgt_tiny, cfg=cfg_tiny)
        _lib = hm._channel_ce_loss(_p, tgt_tiny, cfg=cfg_tiny)
        assert jnp.allclose(_mine, _lib, atol=1e-5), f"{_name}: {_mine} != {_lib}"
        _rows.append(f"| {_name} | {float(_mine):.4f} | {float(_lib):.4f} |")

    mo.md(f"""
    | prediction | hand-written CE | `_channel_ce_loss` |
    |---|---|---|
    {chr(10).join(_rows)}

    Identical, as they must be. Now look at the last row: the prediction is *exactly* the target distribution and the loss is still **not zero**. Next section.
    """)
    return ce_manual, pred_flat, pred_ok, pred_perfect


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Why the loss floor is not zero

    Cross-entropy decomposes:

    $$\underbrace{-\sum_k t_k \log p_k}_{\text{CE}} = \underbrace{-\sum_k t_k \log t_k}_{H(t),\ \text{fixed}} + \underbrace{\sum_k t_k \log \frac{t_k}{p_k}}_{\mathrm{KL}(t \| p) \geq 0}$$

    $H(t)$ depends only on the target, so it is a **constant floor** the optimizer cannot touch. A perfect model drives KL to zero and lands at exactly $H(t)$.

    For a 2-D Gaussian the continuous entropy is $\log(2 \pi e \sigma^2)$, which at $\sigma = 1$ is about $2.84$ nats. The discrete grid value is close to that.

    This matters for reading training curves: **a per-channel CE of ~2.84 is a converged model, not a broken one.** And because `heatmap_ce_loss` *sums* the two endpoint channels within a line before averaging over lines, the reported batch loss floors at roughly twice that.
    """)
    return


@app.cell
def _(cfg_real, cfg_tiny, hm, jnp, mo, prob_tiny, tgt_real):
    def entropy_of(prob_hw):
        p = jnp.reshape(prob_hw, (-1,))
        return -jnp.sum(jnp.where(p > 0, p * jnp.log(jnp.where(p > 0, p, 1.0)), 0.0))

    h_tiny = entropy_of(prob_tiny)
    _prob_real = tgt_real[0] / jnp.sum(tgt_real[0])
    h_real = entropy_of(_prob_real)
    ce_floor_real = hm._channel_ce_loss(
        jnp.log(jnp.maximum(_prob_real, cfg_real.eps)), tgt_real[0], cfg=cfg_real
    )
    theory = float(jnp.log(2 * jnp.pi * jnp.e * cfg_real.sigma**2))

    _mask = jnp.ones((2,), jnp.float32)
    batch_floor = hm.heatmap_ce_loss(
        jnp.log(
            jnp.maximum(
                tgt_real / jnp.sum(tgt_real, axis=(1, 2), keepdims=True), cfg_real.eps
            )
        ),
        tgt_real,
        _mask,
        cfg=cfg_real,
    )

    mo.md(f"""
    | quantity | value (nats) |
    |---|---|
    | `H(t)` tiny 8x8, sigma={cfg_tiny.sigma} | {float(h_tiny):.4f} |
    | `H(t)` real 64x64, sigma={cfg_real.sigma} | {float(h_real):.4f} |
    | CE floor, real, perfect prediction | {float(ce_floor_real):.4f} |
    | continuous theory `log(2*pi*e*sigma^2)` | {theory:.4f} |
    | **`heatmap_ce_loss` floor, both lines supervised** | **{float(batch_floor):.4f}** |
    | max possible entropy `log(64*64)` | {float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32))):.4f} |

    So a run reporting `train/loss` near {float(batch_floor):.2f} has essentially memorized its targets. A run near {float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32))) * 2:.1f} is outputting noise.

    Raising `sigma` raises the floor -- a wider target is a higher-entropy distribution. Comparing losses across runs with different `sigma` is meaningless unless you subtract the floor.
    """)
    return entropy_of, h_real


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Permutation invariance and masking

    Which end of the elytra is "p0" is arbitrary -- the annotator could have clicked them in either order. So the loss takes the **minimum over the two endpoint assignments, within each line**:

    ```
    direct_width  = CE(pred[0], tgt[0]) + CE(pred[1], tgt[1])
    swapped_width = CE(pred[0], tgt[1]) + CE(pred[1], tgt[0])
    width_loss    = min(direct_width, swapped_width)
    ```

    and the same independently for length. Lines are **not** permuted with each other -- width and length keep fixed channel identity, so the head does have to learn which trait is which.

    Then `loss_mask` of shape `[2]` says which of `[width, length]` this sample supervises (BeetlePalooza is `[0, 1]`, length only), and the batch loss is the per-sample loss weighted by active line count over total active count.
    """)
    return


@app.cell
def _(cfg_real, hm, jnp, mo, tgt_real):
    _perfect = jnp.log(
        jnp.maximum(
            tgt_real / jnp.sum(tgt_real, axis=(1, 2), keepdims=True), cfg_real.eps
        )
    )
    _swapped = _perfect[jnp.asarray([1, 0, 3, 2])]  # both lines' endpoints flipped

    _both = jnp.ones((2,), jnp.float32)
    _len_only = jnp.asarray([0.0, 1.0], jnp.float32)
    _wid_only = jnp.asarray([1.0, 0.0], jnp.float32)

    l_direct = hm.heatmap_ce_loss(_perfect, tgt_real, _both, cfg=cfg_real)
    l_swapped = hm.heatmap_ce_loss(_swapped, tgt_real, _both, cfg=cfg_real)
    assert jnp.allclose(l_direct, l_swapped, atol=1e-4), (
        "endpoint swap changed the loss"
    )

    # Mix a good length line with a garbage width line, then mask each out in turn.
    _mixed = (
        _perfect
        .at[0]
        .set(jnp.zeros_like(_perfect[0]))
        .at[1]
        .set(jnp.zeros_like(_perfect[1]))
    )
    mo.md(f"""
    | prediction | mask | loss |
    |---|---|---|
    | perfect | `[1, 1]` | {float(l_direct):.4f} |
    | perfect, **both endpoint pairs flipped** | `[1, 1]` | {float(l_swapped):.4f} |
    | width channels zeroed, length perfect | `[1, 1]` | {float(hm.heatmap_ce_loss(_mixed, tgt_real, _both, cfg=cfg_real)):.4f} |
    | width channels zeroed, length perfect | `[0, 1]` (length only) | {float(hm.heatmap_ce_loss(_mixed, tgt_real, _len_only, cfg=cfg_real)):.4f} |
    | width channels zeroed, length perfect | `[1, 0]` (width only) | {float(hm.heatmap_ce_loss(_mixed, tgt_real, _wid_only, cfg=cfg_real)):.4f} |

    Rows 1-2: flipping the endpoints costs exactly nothing. Rows 3-5: the mask cleanly isolates one line, and the broken width channels contribute {float(hm.heatmap_ce_loss(_mixed, tgt_real, _wid_only, cfg=cfg_real)):.2f} -- the uniform-prediction cost -- only when width is actually supervised.

    A subtlety worth knowing: the min is taken over the *summed* CE of the pair, so a single channel cannot flip independently. And the min is non-differentiable at the tie point, though gradients are fine off the tie.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Spatial soft-argmax decoding

    To get a coordinate out of a heatmap, take the full softmax over the grid and then the probability-weighted expectation of the coordinate axes:

    $$\hat{x} = \sum_{ij} p_{ij}\, j \qquad \hat{y} = \sum_{ij} p_{ij}\, i$$

    Then map back to image space with the inverse UDP transform. Logits are max-subtracted first, which does not change the softmax but keeps `exp` from overflowing.

    Two properties to internalize:

    - It is **differentiable**, unlike hard argmax, and it gives **sub-pixel** answers.
    - It is taken over the **entire map** -- no windowing, no local refinement. So *every* cell votes, and a diffuse or bimodal map drags the estimate toward the grid center. This is the single most important failure mode.
    """)
    return


@app.cell
def _(cfg_tiny, hm, jnn, jnp, make_logits):
    def softargmax(logits_nhw, *, cfg):
        """Soft-argmax, written out. Returns [n, 2] in (x, y) heatmap space."""
        n, h, w = logits_nhw.shape
        axis = jnp.arange(cfg.heatmap_size, dtype=jnp.float32)
        centered = logits_nhw - jnp.max(logits_nhw, axis=(1, 2), keepdims=True)
        probs = jnp.reshape(
            jnn.softmax(jnp.reshape(centered, (n, h * w)), axis=1), (n, h, w)
        )
        x = jnp.sum(probs * axis[None, None, :], axis=(1, 2))
        y = jnp.sum(probs * axis[None, :, None], axis=(1, 2))
        return jnp.stack([x, y], axis=1)

    # Four canonical toy heatmaps on the 8x8 grid. True point is (2.0, 5.0) where applicable.
    # logaddexp of two log-Gaussians is exactly the log of their mixture.
    true_xy = jnp.asarray([2.0, 5.0], jnp.float32)
    toys = {
        "sharp": make_logits(true_xy, size=8, sigma=0.8),
        "diffuse": make_logits(true_xy, size=8, sigma=2.5),
        "bimodal": jnp.logaddexp(
            make_logits(jnp.asarray([1.0, 1.0], jnp.float32), size=8, sigma=0.8),
            make_logits(jnp.asarray([6.0, 6.0], jnp.float32), size=8, sigma=0.8),
        ),
        "uniform": jnp.zeros((8, 8), jnp.float32),
    }
    toy_logits = jnp.stack(list(toys.values()))

    _mine = softargmax(toy_logits, cfg=cfg_tiny)
    _lib = hm._softargmax_points(toy_logits, cfg=cfg_tiny)
    assert jnp.allclose(_mine, _lib, atol=1e-5), (
        "hand-written soft-argmax != _softargmax_points"
    )
    toy_pts = _mine
    return softargmax, toy_logits, toy_pts, toys, true_xy


@app.cell
def _(
    cfg_tiny, entropy_of, hm, jnn, jnp, mo, np, plt, toy_logits, toy_pts, toys, true_xy
):
    def _fig_toys():
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
        for ax, (name, lg), pt in zip(axes, toys.items(), toy_pts):
            probs = jnn.softmax(jnp.reshape(lg, (-1,))).reshape(8, 8)
            ax.imshow(np.asarray(probs), cmap="magma", interpolation="nearest", vmin=0)
            hard = jnp.unravel_index(jnp.argmax(lg), (8, 8))
            ax.scatter(
                [float(pt[0])],
                [float(pt[1])],
                marker="o",
                s=110,
                facecolors="none",
                edgecolors="cyan",
                linewidths=2,
                label="soft-argmax",
            )
            ax.scatter(
                [float(hard[1])],
                [float(hard[0])],
                marker="x",
                s=90,
                c="lime",
                label="hard argmax",
            )
            ax.scatter(
                [float(true_xy[0])],
                [float(true_xy[1])],
                marker="+",
                s=110,
                c="white",
                label="true",
            )
            ax.set_title(name)
            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
        axes[0].legend(loc="lower right", fontsize=7)
        fig.tight_layout()
        return fig

    _rows = []
    for _name, _lg, _pt in zip(toys, toy_logits, toy_pts):
        _hard = jnp.unravel_index(jnp.argmax(_lg), (8, 8))
        _p = jnn.softmax(jnp.reshape(_lg, (-1,)))
        _h = entropy_of(_p)
        _err = float(jnp.linalg.norm(_pt - true_xy))
        _img = hm.heatmap_to_image_udp(_pt, cfg=cfg_tiny)
        _rows.append(
            f"| {_name} | ({float(_pt[0]):.3f}, {float(_pt[1]):.3f}) | ({float(_hard[1])}, {float(_hard[0])}) | ({float(_img[0]):.2f}, {float(_img[1]):.2f}) | {_err:.3f} | {float(_h):.3f} |"
        )

    mo.vstack([
        _fig_toys(),
        mo.md(f"""
    | heatmap | soft-argmax `(x, y)` | hard argmax | image space | dist from true | entropy |
    |---|---|---|---|---|---|
    {chr(10).join(_rows)}

    All four are predicted `sigma` settings on the same true point `(2, 5)`: sharp is `sigma=0.8`, diffuse is `sigma=2.5`, bimodal is an equal mixture of two `sigma=0.8` modes at `(1, 1)` and `(6, 6)`, uniform is all-zero logits.

    - **sharp**: soft-argmax nails it, and would give a sub-pixel answer if the true point were between cells. Hard argmax is stuck on integers.
    - **diffuse**: still centered on the right blob, but the grid **truncates** the tails asymmetrically -- the point is nearer the top-left corner, so more mass is clipped on that side and the estimate slides {float(jnp.linalg.norm(toy_pts[1] - true_xy)):.2f} cells **toward the grid center** `(3.5, 3.5)`. Every diffuse prediction is biased toward the middle of the crop, and the bias grows with the predicted width.
    - **bimodal**: the decoded point sits in the empty valley between the two modes -- a location the model assigned almost zero probability. This is the dangerous case: the coordinate looks like a confident answer and is nowhere near either candidate. Hard argmax at least picks a real mode.
    - **uniform**: exactly the grid center, every time. A collapsed head produces a plausible-looking beetle-shaped measurement in the middle of the crop.

    Entropy separates all four (section 7), which is exactly why it is the acquisition signal.
    """),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Logit scale is exactly a width

    Soft-argmax has no temperature parameter -- but the *scale* of the logits is a learned temperature, and for a Gaussian-shaped logit map the relationship is exact. Since the logits are $-d^2 / 2\sigma^2$, multiplying them by $\alpha$ gives $-d^2 / 2(\sigma/\sqrt{\alpha})^2$:

    $$\alpha \cdot \text{logits}(\sigma) = \text{logits}\left(\sigma / \sqrt{\alpha}\right)$$

    **Scaling logits up by $\alpha$ is the same thing as shrinking the predicted blob by $\sqrt{\alpha}$.** Confidence and logit magnitude are the same quantity. So:

    - $\alpha \to 0$: predicted sigma goes to infinity, distribution goes uniform, estimate goes to the grid center.
    - $\alpha \to \infty$: predicted sigma goes to zero, distribution goes one-hot, estimate snaps to the **integer** hard-argmax cell, losing sub-pixel precision.

    For a target genuinely between cells there is therefore an *intermediate* optimum. The plot puts the true point at `(3.3, 4.7)` -- deliberately off-grid -- and sweeps $\alpha$.
    """)
    return


@app.cell
def _(cfg_tiny, entropy_of, jnn, jnp, make_logits, np, plt, softargmax):
    def _fig_scale():
        true_off = jnp.asarray([3.3, 4.7], jnp.float32)
        base = make_logits(true_off, size=8, sigma=1.0)
        # The identity: scaling logits by alpha == shrinking sigma by sqrt(alpha).
        assert jnp.allclose(
            3.0 * base,
            make_logits(true_off, size=8, sigma=1.0 / jnp.sqrt(3.0)),
            atol=1e-4,
        )

        scales = np.logspace(-1.5, 1.8, 60)
        errs, ents = [], []
        for a in scales:
            lg = (float(a) * base)[None]
            errs.append(
                float(jnp.linalg.norm(softargmax(lg, cfg=cfg_tiny)[0] - true_off))
            )
            ents.append(float(entropy_of(jnn.softmax(jnp.reshape(lg[0], (-1,))))))
        best = scales[int(np.argmin(errs))]

        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(scales, errs, color="tab:red", label="soft-argmax error")
        ax.axvline(best, ls=":", c="gray")
        hard_err = float(
            jnp.linalg.norm(jnp.asarray([3.0, 5.0], jnp.float32) - true_off)
        )
        ax.axhline(
            hard_err,
            ls="--",
            c="tab:red",
            alpha=0.5,
            label=f"hard argmax error ({hard_err:.2f})",
        )
        ax.set_xscale("log")
        ax.set_xlabel("logit scale alpha  (predicted sigma = 1 / sqrt(alpha))")
        ax.set_ylabel("distance from true point (heatmap cells)", color="tab:red")
        ax2 = ax.twinx()
        ax2.plot(scales, ents, color="tab:blue")
        ax2.set_ylabel("entropy (nats)", color="tab:blue")
        ax.set_title(f"true point (3.3, 4.7); best alpha ~ {best:.2f}")
        ax.legend(loc="upper center", fontsize=8)
        fig.tight_layout()
        return fig

    _fig_scale()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Entropy as uncertainty

    The uncertainty score is the **Shannon entropy of the spatial softmax distribution**, per channel:

    $$H = -\sum_k p_k \log p_k$$

    then averaged over the 4 channels to give `mean_entropy` (`inference.py`). This is the acquisition function for active learning.

    - Units are nats. Max is $\log(H \cdot W) = \log 4096 = 8.318$ for the real config.
    - It is **not** calibrated to pixel error. It measures how spread out the predicted distribution is, which correlates with error but weakly -- the paper notes Spearman rho ~ 0.12 on val.
    - `get_diagnostics` also returns `max_logit` and a `near_uniform` flag: normalized entropy `H / log(H*W) >= 0.98`. That is a **collapse detector**, not a soft uncertainty -- it fires when a channel has given up entirely.

    An intuition worth carrying: for a Gaussian blob, entropy is roughly $\log(2 \pi e \sigma^2)$, so `H` is essentially a **log-area** measure. Each +1 nat means the credible region got about `e = 2.72` times larger in area, i.e. `1.65` times wider.
    """)
    return


@app.cell
def _(cfg_real, hm, jnp, make_logits, mo):
    def _channel(kind: str, *, size: int):
        at = jnp.asarray([20.0, 30.0], jnp.float32)
        if kind == "sharp":
            return make_logits(at, size=size, sigma=1.0)
        if kind == "sharp, logits + 5":
            return make_logits(at, size=size, sigma=1.0) + 5.0
        if kind == "diffuse":
            return make_logits(at, size=size, sigma=8.0)
        if kind == "bimodal":
            a = make_logits(
                jnp.asarray([12.0, 12.0], jnp.float32), size=size, sigma=1.5
            )
            b = make_logits(
                jnp.asarray([50.0, 50.0], jnp.float32), size=size, sigma=1.5
            )
            return jnp.logaddexp(a, b)
        assert kind == "collapsed", f"unknown kind {kind}"
        return jnp.zeros((size, size), jnp.float32)

    kinds = ["sharp", "sharp, logits + 5", "diffuse", "bimodal", "collapsed"]
    # One batch sample per kind, with all 4 channels of that kind.
    batch_logits = jnp.stack([
        jnp.stack([_channel(k, size=cfg_real.heatmap_size)] * 4) for k in kinds
    ])
    max_logit_bc, entropy_bc, near_uniform_bc = hm.get_diagnostics(
        batch_logits, cfg=cfg_real
    )
    mean_entropy_b = jnp.mean(entropy_bc, axis=1)
    max_h = float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32)))

    _rows = []
    for _i, _k in enumerate(kinds):
        _c = hm.heatmaps_to_coords(batch_logits[_i], cfg=cfg_real)[0, 0]
        _rows.append(
            f"| {_k} | {float(max_logit_bc[_i, 0]):.2f} | {float(mean_entropy_b[_i]):.3f} | {float(mean_entropy_b[_i]) / max_h:.3f} | {'**YES**' if float(near_uniform_bc[_i, 0]) > 0 else 'no'} | ({float(_c[0]):.1f}, {float(_c[1]):.1f}) |"
        )

    mo.md(f"""
    Real config, one sample per kind, 4 identical channels each. Max entropy = `log({cfg_real.heatmap_size**2})` = {max_h:.3f} nats. The first three are centered on heatmap `(20, 30)` = image `({float(hm.heatmap_to_image_udp(jnp.asarray([20.0, 30.0], jnp.float32), cfg=cfg_real)[0]):.1f}, {float(hm.heatmap_to_image_udp(jnp.asarray([20.0, 30.0], jnp.float32), cfg=cfg_real)[1]):.1f})`; the bimodal one has modes at heatmap `(12, 12)` and `(50, 50)`.

    | sample | `max_logit` | `mean_entropy` | normalized | `near_uniform` (>= {hm.NEAR_UNIFORM_ENTROPY_FRAC}) | decoded width_p0 (image px) |
    |---|---|---|---|---|---|
    {chr(10).join(_rows)}

    Four things to take from this table:

    1. **Entropy is a log-area measure and the numbers prove it.** sharp (`sigma=1`) reads {float(mean_entropy_b[0]):.3f} nats against the theoretical `log(2*pi*e*1)` = {float(jnp.log(2 * jnp.pi * jnp.e)):.3f}. diffuse (`sigma=8`) reads {float(mean_entropy_b[2]):.3f}, higher by {float(mean_entropy_b[2] - mean_entropy_b[0]):.2f} nats -- and `log(8^2)` = {float(jnp.log(jnp.asarray(64.0))):.2f}. The gap *is* the log of the area ratio.
    2. **`max_logit` is not a confidence signal.** Rows 1 and 2 are the identical distribution with a constant added to every logit: same entropy, same decoded point, `max_logit` moved by 5. Softmax is shift-invariant; `max_logit` is not. Treat it as a numerical-health check, not an uncertainty.
    3. **`near_uniform` only catches total collapse.** The bimodal sample decodes to ({float(hm.heatmaps_to_coords(batch_logits[3], cfg=cfg_real)[0, 0, 0]):.1f}, {float(hm.heatmaps_to_coords(batch_logits[3], cfg=cfg_real)[0, 0, 1]):.1f}) -- the exact midpoint of its two modes, in a region it assigned essentially zero probability -- yet its normalized entropy is {float(mean_entropy_b[3]) / max_h:.2f}, nowhere near the 0.98 flag. Entropy *ranks* it as uncertain; the boolean does not fire. The flag is a training-collapse alarm, not an error detector.
    4. **The collapsed row is what an untrained head looks like**, and its decoded point is the image center ({cfg_real.image_size / 2 - 0.5:.1f}, {cfg_real.image_size / 2 - 0.5:.1f}) -- a perfectly plausible-looking measurement carrying no information at all.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. The deconv block decoder

    The head that produces those logits. DINOv3 ViT-S/16 is **frozen** (`jax.lax.stop_gradient` on the patch tokens), so every trainable parameter lives in these three blocks.

    The `256 x 256` image becomes a `16 x 16` grid of 384-dim patch tokens. Reshape `(h w) d -> d h w` and it is an ordinary `[384, 16, 16]` feature map. Then two transposed-convolution blocks each double the resolution, and a `1x1` conv projects to the 4 endpoint channels:

    ```
    [384, 16, 16]  patch tokens, reshaped
      -> deconv1 (k=4, s=2, p=1) -> GroupNorm(32) -> ReLU  -> [256, 32, 32]
      -> deconv2 (k=4, s=2, p=1) -> GroupNorm(32) -> ReLU  -> [128, 64, 64]
      -> out_conv (1x1)                                    -> [  4, 64, 64]
    ```

    The output size of a transposed conv is

    $$H_{out} = (H_{in} - 1)\,s - 2p + k$$

    With `k=4, s=2, p=1` this is exactly `2 * H_in`, which is why that particular triple is the standard choice -- it doubles cleanly with no off-by-one.

    A third block exists (`deconv3_channels`, default 0) and is disabled; enabling it would give a `128 x 128` heatmap. **GroupNorm** rather than BatchNorm because batches are small and GroupNorm's statistics do not depend on batch composition. `groupnorm_groups=32` must divide every channel count -- that is asserted in the config.
    """)
    return


@app.cell
def _(eqx, jax, jnn, jnp, mo):
    def make_decoder(
        *,
        d_model: int = 384,
        c1: int = 256,
        c2: int = 128,
        groups: int = 32,
        out: int = 4,
        key,
    ):
        """The trainable half of btx.modeling.heatmap.Model, without the DINOv3 checkpoint."""
        k1, k2, k3 = jax.random.split(key, 3)
        return {
            "deconv1": eqx.nn.ConvTranspose2d(
                d_model, c1, kernel_size=4, stride=2, padding=1, key=k1
            ),
            "gn1": eqx.nn.GroupNorm(groups=groups, channels=c1),
            "deconv2": eqx.nn.ConvTranspose2d(
                c1, c2, kernel_size=4, stride=2, padding=1, key=k2
            ),
            "gn2": eqx.nn.GroupNorm(groups=groups, channels=c2),
            "out_conv": eqx.nn.Conv2d(
                c2, out, kernel_size=1, stride=1, padding=0, key=k3
            ),
        }

    def run_decoder(dec, feat_dhw):
        """Returns (logits, trace) where trace is [(stage_name, shape), ...]."""
        trace = [("patch tokens", tuple(feat_dhw.shape))]
        x = jnn.relu(dec["gn1"](dec["deconv1"](feat_dhw)))
        trace.append(("deconv1 + GN + ReLU", tuple(x.shape)))
        x = jnn.relu(dec["gn2"](dec["deconv2"](x)))
        trace.append(("deconv2 + GN + ReLU", tuple(x.shape)))
        x = dec["out_conv"](x)
        trace.append(("out_conv 1x1", tuple(x.shape)))
        return x, trace

    dec_real = make_decoder(key=jax.random.key(0))
    _feat = jax.random.normal(jax.random.key(1), (384, 16, 16), jnp.float32)
    logits_untrained, _trace = run_decoder(dec_real, _feat)
    assert logits_untrained.shape == (4, 64, 64), f"got {logits_untrained.shape}"

    def _params(m):
        return sum(int(x.size) for x in jax.tree.leaves(eqx.filter(m, eqx.is_array)))

    _pcount = {k: _params(v) for k, v in dec_real.items()}
    _rows = [f"| `{k}` | {v:,} |" for k, v in _pcount.items()]

    mo.md(f"""
    **Shape trace** (real config, one image):

    | stage | shape |
    |---|---|
    {chr(10).join(f"| {n} | `{s}` |" for n, s in _trace)}

    **Trainable parameters** -- everything below is trained; the 21M-parameter ViT above it is not:

    | module | params |
    |---|---|
    {chr(10).join(_rows)}
    | **total** | **{sum(_pcount.values()):,}** |

    `deconv1` alone is {100 * _pcount["deconv1"] / sum(_pcount.values()):.0f}% of the head, because `384 * 256 * 4 * 4` is a lot of weights. The `out_conv` is {_pcount["out_conv"]:,} parameters -- a 1x1 conv is just a per-pixel linear map from 128 features to 4 endpoint scores.

    One consequence of the architecture worth stating plainly: the heatmap is `64 x 64` but the *information* enters at `16 x 16`. The decoder is interpolating learned patterns up by 4x; it cannot resolve detail finer than the ViT patch grid carries. Sub-pixel accuracy comes from the soft-argmax expectation, not from the deconvolutions inventing resolution.
    """)
    return dec_real, logits_untrained, make_decoder, run_decoder


@app.cell
def _(entropy_of, hm, jnn, jnp, logits_untrained, mo):
    _p0 = jnn.softmax(jnp.reshape(logits_untrained[0], (-1,)))
    _h0 = float(entropy_of(_p0))
    _c = hm.heatmaps_to_coords(
        logits_untrained, cfg=hm.Config(image_size=256, heatmap_size=64, sigma=1.0)
    )
    mo.md(f"""
    Sanity check on the **randomly initialized** head above, fed random features: channel 0 entropy is {_h0:.3f} nats out of {float(jnp.log(jnp.asarray(4096.0))):.3f}, normalized {_h0 / float(jnp.log(jnp.asarray(4096.0))):.3f}, and it decodes width_p0 to ({float(_c[0, 0, 0]):.1f}, {float(_c[0, 0, 1]):.1f}) -- near the image center ({256 / 2 - 0.5:.1f}, {256 / 2 - 0.5:.1f}).

    That is the expected behavior at init: near-uniform logits, everything decoded to the middle. It is also exactly what a *collapsed* trained model looks like, which is why `near_uniform_frac` is worth logging during training -- it tells you whether the head ever left initialization.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Sandbox

    A single endpoint at the real config. The target is a `sigma=1` Gaussian at the true image coordinate. The prediction is a two-component Gaussian mixture: one mode at `true + offset`, one spurious mode fixed at heatmap `(52, 12)`, with `w` of the probability mass in the spurious one.

    Watch how CE, decoded error, and entropy respond differently to each knob -- the three do not move together, and that is the point.
    """)
    return


@app.cell
def _(mo):
    s_off = mo.ui.slider(
        0.0, 40.0, step=1.0, value=0.0, label="prediction offset (image px)"
    )
    s_sigma = mo.ui.slider(
        0.5, 12.0, step=0.5, value=1.0, label="predicted sigma (hm px)"
    )
    s_second = mo.ui.slider(
        0.0, 0.9, step=0.05, value=0.0, label="prob mass in second mode"
    )
    mo.hstack([s_off, s_sigma, s_second])
    return s_off, s_second, s_sigma


@app.cell
def _(
    cfg_real,
    entropy_of,
    hm,
    jnn,
    jnp,
    make_gaussian,
    make_logits,
    mo,
    np,
    plt,
    s_off,
    s_second,
    s_sigma,
):
    sb_true_img = jnp.asarray([96.0, 140.0], jnp.float32)
    sb_true_hm = hm.image_to_heatmap_udp(sb_true_img, cfg=cfg_real)
    sb_tgt = make_gaussian(sb_true_hm, size=cfg_real.heatmap_size, sigma=cfg_real.sigma)

    sb_mode1 = sb_true_hm + jnp.asarray(
        [s_off.value / cfg_real.downsample, 0.0], jnp.float32
    )
    sb_mode2 = jnp.asarray([52.0, 12.0], jnp.float32)
    _w = float(s_second.value)
    # Log of the mixture (1-w)*N(mode1) + w*N(mode2), so w is literally the second mode's probability mass.
    sb_logits = jnp.logaddexp(
        jnp.log(max(1.0 - _w, 1e-30))
        + make_logits(sb_mode1, size=cfg_real.heatmap_size, sigma=s_sigma.value),
        jnp.log(max(_w, 1e-30))
        + make_logits(sb_mode2, size=cfg_real.heatmap_size, sigma=s_sigma.value),
    )

    sb_ce = hm._channel_ce_loss(sb_logits, sb_tgt, cfg=cfg_real)
    sb_probs = jnn.softmax(jnp.reshape(sb_logits, (-1,))).reshape(
        cfg_real.heatmap_size, cfg_real.heatmap_size
    )
    sb_h = entropy_of(sb_probs)
    sb_dec_hm = hm._softargmax_points(sb_logits[None], cfg=cfg_real)[0]
    sb_dec_img = hm.heatmap_to_image_udp(sb_dec_hm, cfg=cfg_real)
    sb_err_px = float(jnp.linalg.norm(sb_dec_img - sb_true_img))
    sb_floor = float(entropy_of(sb_tgt / jnp.sum(sb_tgt)))
    # Soft-argmax of a mixture is the mass-weighted average of the component means (exact up to grid truncation).
    sb_mix_hm = (1.0 - _w) * sb_mode1 + _w * sb_mode2

    def _fig_sandbox():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        axes[0].imshow(
            np.asarray(sb_tgt / sb_tgt.sum()), cmap="magma", interpolation="nearest"
        )
        axes[0].set_title("target distribution")
        axes[1].imshow(np.asarray(sb_probs), cmap="magma", interpolation="nearest")
        axes[1].set_title("predicted distribution")
        for ax in axes:
            ax.scatter(
                [float(sb_true_hm[0])],
                [float(sb_true_hm[1])],
                marker="+",
                s=140,
                c="white",
                label="true",
            )
            ax.scatter(
                [float(sb_dec_hm[0])],
                [float(sb_dec_hm[1])],
                marker="o",
                s=120,
                facecolors="none",
                edgecolors="cyan",
                linewidths=2,
                label="decoded",
            )
        axes[1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        return fig

    mo.vstack([
        _fig_sandbox(),
        mo.md(f"""
    | quantity | value |
    |---|---|
    | per-channel CE | **{float(sb_ce):.4f}** nats |
    | CE floor for this target `H(t)` | {sb_floor:.4f} nats |
    | excess over floor, i.e. `KL(t \\|\\| p)` | {float(sb_ce) - sb_floor:.4f} nats |
    | entropy of prediction | {float(sb_h):.4f} / {float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32))):.3f} nats ({float(sb_h) / float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32))):.3f} normalized) |
    | `near_uniform` fires | {"YES" if float(sb_h) / float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32))) >= hm.NEAR_UNIFORM_ENTROPY_FRAC else "no"} |
    | true point (image px) | ({float(sb_true_img[0]):.2f}, {float(sb_true_img[1]):.2f}) |
    | decoded point (image px) | ({float(sb_dec_img[0]):.2f}, {float(sb_dec_img[1]):.2f}) |
    | **decoded error** | **{sb_err_px:.2f} image px** |
    | mixture mean `(1-w)*m1 + w*m2` (hm) | ({float(sb_mix_hm[0]):.3f}, {float(sb_mix_hm[1]):.3f}) vs decoded ({float(sb_dec_hm[0]):.3f}, {float(sb_dec_hm[1]):.3f}) |

    That last row is the key identity: **soft-argmax of a mixture is the mass-weighted average of the component means.** Expectation is linear, so it cannot help but average the modes. It matches to the digit until the blobs get wide enough to be clipped by the grid edge.

    Things to try:

    - **offset only** (sigma 1, w 0): loss and error rise together, and `KL` tracks the offset cleanly. This is the well-behaved regime the loss was designed for.
    - **sigma up, offset 0, w 0**: the prediction stays centered correctly and error stays near zero, but entropy climbs as `log(2*pi*e*sigma^2)`. Here entropy is honestly reporting low confidence about a correct answer -- uncertainty and error are decoupled.
    - **w up to 0.5, offset 0**: the decoded point marches away from the true mode toward the spurious one and ends up in empty space between them. Error explodes while CE rises only modestly, because CE cares about how much mass sits on the target cells and is indifferent to *where* the leftover mass goes. Entropy does catch it. This is the concrete argument for why entropy earns its place as the acquisition function, and why a decoded coordinate on its own is not auditable.
    - **sigma to 12**: entropy climbs to within a nat of the {float(jnp.log(jnp.asarray(cfg_real.heatmap_size**2, jnp.float32))):.2f} ceiling and CE more than doubles, yet the decoded point only drifts a couple of pixels toward the image center ({cfg_real.image_size / 2 - 0.5:.1f}, {cfg_real.image_size / 2 - 0.5:.1f}) -- the mixture-mean row stops matching exactly because the grid is now clipping the blob. Wide-but-centered is the case where entropy looks alarming and the coordinate is still fine.
    """),
    ])
    return


if __name__ == "__main__":
    app.run()
