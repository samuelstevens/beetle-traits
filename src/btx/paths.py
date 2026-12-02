"""Where the training recipes in `configs/` find their inputs.

Set `BTX_DATA_ROOT` to a directory laid out like this:

    $BTX_DATA_ROOT/
      hawaii/                       btx.scripts.download --dataset hawaii --dump-to $BTX_DATA_ROOT/hawaii
      beetlepalooza/                btx.scripts.download --dataset beetlepalooza --dump-to $BTX_DATA_ROOT/beetlepalooza
      biorepo/                      NEON BioRepo crops and annotations (TODO: not public yet)
        annotations.json            base annotations (804 beetles)
        active_learning.json        active-learning rounds 1 and 2 (941 beetles)
        scalebar_clips/clips.json   scale-bar training clips
      dinov3/                       DINOv3 converted to Equinox (see README, "Retraining")
        dinov3_vitb16.eqx
        dinov3_vits16.eqx

If `BTX_DATA_ROOT` is unset, the recipes use the locations the original runs used on the Ohio Supercomputer Center. Any single path can still be overridden on the command line (e.g. `--biorepo.root`), since command-line values take precedence over a sweep file.
"""

import dataclasses
import os
import pathlib

import beartype


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class DataPaths:
    hawaii_dpath: pathlib.Path
    """Hawaii-beetles download."""
    beetlepalooza_dpath: pathlib.Path
    """2018-NEON-beetles (BeetlePalooza) download."""
    biorepo_dpath: pathlib.Path
    """Root that BioRepo annotation `rel_*` paths are relative to."""
    biorepo_anns_fpath: pathlib.Path
    """Base BioRepo annotations; split into train and val by tray."""
    biorepo_al_anns_fpath: pathlib.Path
    """Active-learning BioRepo annotations; always used for training."""
    scalebar_clips_fpath: pathlib.Path
    """Scale-bar training clips (made by btx.scripts.make_scalebar_clips)."""
    dinov3_dpath: pathlib.Path
    """Directory holding dinov3_vitb16.eqx and dinov3_vits16.eqx."""


_OSC = DataPaths(
    hawaii_dpath=pathlib.Path("/fs/ess/PAS2136/samuelstevens/datasets/hawaii-beetles"),
    beetlepalooza_dpath=pathlib.Path(
        "/fs/ess/PAS2136/samuelstevens/datasets/beetlepalooza-beetles"
    ),
    biorepo_dpath=pathlib.Path("/fs/ess/PAS2136/cain429/beetles/Subset-Exp"),
    biorepo_anns_fpath=pathlib.Path(
        "/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json"
    ),
    biorepo_al_anns_fpath=pathlib.Path(
        "/fs/ess/PAS2136/cain429/beetles/active_learning_round2/round2/annotations.json"
    ),
    scalebar_clips_fpath=pathlib.Path(
        "/fs/ess/PAS2136/cain429/beetles/beetle-traits/scalebar_clips/clips_ess.json"
    ),
    dinov3_dpath=pathlib.Path("/fs/ess/PAS2136/samuelstevens/models/dinov3-jax"),
)


@beartype.beartype
def get_data_paths() -> DataPaths:
    """Paths under `$BTX_DATA_ROOT` if set, else the original OSC locations."""
    root = os.environ.get("BTX_DATA_ROOT")
    if root is None:
        return _OSC
    root_dpath = pathlib.Path(root)
    msg = f"BTX_DATA_ROOT is not a directory: '{root_dpath}'"
    assert root_dpath.is_dir(), msg
    biorepo_dpath = root_dpath / "biorepo"
    return DataPaths(
        hawaii_dpath=root_dpath / "hawaii",
        beetlepalooza_dpath=root_dpath / "beetlepalooza",
        biorepo_dpath=biorepo_dpath,
        biorepo_anns_fpath=biorepo_dpath / "annotations.json",
        biorepo_al_anns_fpath=biorepo_dpath / "active_learning.json",
        scalebar_clips_fpath=biorepo_dpath / "scalebar_clips" / "clips.json",
        dinov3_dpath=root_dpath / "dinov3",
    )
