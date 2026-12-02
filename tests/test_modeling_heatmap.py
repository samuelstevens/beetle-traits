import pathlib

import jax
import jax.numpy as jnp
import pytest

from btx.modeling import dinov3, heatmap


@pytest.mark.parametrize(
    ("embed_dim", "num_heads"),
    [
        (384, 6),
        (768, 12),
        (1024, 16),
    ],
)
def test_heatmap_model_forward_shape_is_stable_across_vit_sizes(
    monkeypatch: pytest.MonkeyPatch,
    embed_dim: int,
    num_heads: int,
):
    vit_cfg = dinov3.Config(
        img_size=256,
        patch_size=16,
        embed_dim=embed_dim,
        num_heads=num_heads,
        depth=0,
        pos_embed_rope_dtype="fp32",
    )

    def _load_stub(_fpath: pathlib.Path) -> dinov3.VisionTransformer:
        return dinov3.VisionTransformer(vit_cfg, key=jax.random.key(0))

    monkeypatch.setattr(dinov3, "load", _load_stub)
    cfg = heatmap.Heatmap(dinov3_ckpt=pathlib.Path("unused.eqx"))
    model = heatmap.Model(cfg, key=jax.random.key(1))

    img_hwc = jnp.zeros((256, 256, 3), dtype=jnp.float32)
    logits_chw = model(img_hwc)

    assert logits_chw.shape == (4, 64, 64)
    assert jnp.isfinite(logits_chw).all()


def test_heatmap_model_forward_asserts_on_input_size_mismatch(
    monkeypatch: pytest.MonkeyPatch,
):
    vit_cfg = dinov3.Config(
        img_size=256,
        patch_size=16,
        embed_dim=384,
        num_heads=6,
        depth=0,
        pos_embed_rope_dtype="fp32",
    )

    def _load_stub(_fpath: pathlib.Path) -> dinov3.VisionTransformer:
        return dinov3.VisionTransformer(vit_cfg, key=jax.random.key(0))

    monkeypatch.setattr(dinov3, "load", _load_stub)
    cfg = heatmap.Heatmap(dinov3_ckpt=pathlib.Path("unused.eqx"))
    model = heatmap.Model(cfg, key=jax.random.key(1))
    img_hwc = jnp.zeros((250, 250, 3), dtype=jnp.float32)

    with pytest.raises(AssertionError, match="patch_size=16"):
        _ = model(img_hwc)


@pytest.mark.slow
def test_heatmap_model_forward_with_real_vits_checkpoint(jax_path: str):
    if not jax_path.endswith("dinov3_vits16.eqx"):
        return

    cfg = heatmap.Heatmap(dinov3_ckpt=pathlib.Path(jax_path))
    model = heatmap.Model(cfg, key=jax.random.key(0))
    img_hwc = jnp.zeros((256, 256, 3), dtype=jnp.float32)
    logits_chw = model(img_hwc)
    assert logits_chw.shape == (4, 64, 64)
    assert jnp.isfinite(logits_chw).all()


def test_load_ckpt_without_dinov3_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    import equinox as eqx
    import numpy as np

    import btx.modeling
    import btx.objectives.heatmap

    vit_cfg = dinov3.Config(
        img_size=256,
        patch_size=16,
        embed_dim=384,
        num_heads=6,
        depth=1,
        pos_embed_rope_dtype="fp32",
    )

    with monkeypatch.context() as m:
        m.setattr(
            dinov3,
            "load",
            lambda _fpath: dinov3.VisionTransformer(vit_cfg, key=jax.random.key(0)),
        )
        cfg = heatmap.Heatmap(dinov3_ckpt=tmp_path / "missing.eqx")
        model = heatmap.Model(cfg, key=jax.random.key(1))

    ckpt_fpath = tmp_path / "model.eqx"
    btx.modeling.save_ckpt(model, cfg, btx.objectives.heatmap.Config(), ckpt_fpath)

    # dinov3.load is no longer stubbed and the DINOv3 file does not exist, so this only works if load_ckpt rebuilds the ViT from the header.
    assert not cfg.dinov3_ckpt.exists()
    loaded, _, _ = btx.modeling.load_ckpt(ckpt_fpath, key=jax.random.key(2))

    old = jax.tree.leaves(eqx.filter(model, eqx.is_array))
    new = jax.tree.leaves(eqx.filter(loaded, eqx.is_array))
    assert len(old) == len(new)
    for a, b in zip(old, new):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
