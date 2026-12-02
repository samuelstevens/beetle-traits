"""Download a training dataset from Hugging Face, pinned to the revision the released models were trained on.

Each dataset is pinned to a fixed commit, so reruns fetch exactly the same files. Downloads resume: rerunning skips files that are already complete, and transient errors (rate limits, 5xx, timeouts) are retried with backoff.

USAGE:
------
  uv run python -m btx.scripts.download --dataset hawaii
  uv run python -m btx.scripts.download --dataset beetlepalooza --dump-to /fs/ess/PAS2136/<you>/beetlepalooza

Then format with `btx.scripts.format_hawaii` / `btx.scripts.format_beetlepalooza`, pointing their `--hf-root` at `--dump-to`.
"""

import dataclasses
import logging
import pathlib
import random
import time
import typing as tp

import beartype
import huggingface_hub as hfhub
import requests
import tyro

logger = logging.getLogger("download")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Source:
    repo_id: str
    revision: str
    """Full commit SHA of the dataset revision used for the released models."""
    allow_patterns: tuple[str, ...] | None
    """Files to fetch; None fetches the whole repo."""
    default_dpath: pathlib.Path


SOURCES: dict[str, Source] = {
    "hawaii": Source(
        repo_id="imageomics/Hawaii-beetles",
        revision="a6a3ee5a3d38933a854e20dd338daaba7b3e912c",
        allow_patterns=("*.png", "*.csv", "README.md"),
        default_dpath=pathlib.Path("data/hawaii"),
    ),
    "beetlepalooza": Source(
        repo_id="imageomics/2018-NEON-beetles",
        revision="a596e652a97e02ba759cfcba240130b8e8eb3bee",
        allow_patterns=None,
        default_dpath=pathlib.Path("data/beetlepalooza"),
    ),
}


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    dataset: tp.Literal["hawaii", "beetlepalooza"]
    """Which dataset to download."""
    dump_to: pathlib.Path | None = None
    """Where to put it. Defaults to data/<dataset>."""
    max_workers: int = 8
    """Parallel downloads. Dropped to 1 after a rate limit or timeout."""
    max_attempts: int = 20
    """Give up after this many failed attempts."""
    sleep_s: float = 60.0
    """Base wait before retrying; doubles per attempt, capped at 1 hour."""


@beartype.beartype
def is_transient(err: Exception) -> bool:
    """Rate limits, server errors and network failures are worth retrying; other HTTP errors (404, 401) are not."""
    if isinstance(err, (requests.ConnectionError, requests.Timeout)):
        return True
    resp = getattr(err, "response", None)
    status = getattr(resp, "status_code", None)
    return status == 429 or (status is not None and status >= 500)


@beartype.beartype
def main(cfg: Config) -> None:
    src = SOURCES[cfg.dataset]
    dump_to = cfg.dump_to or src.default_dpath
    logger.info("Downloading %s@%s to '%s'.", src.repo_id, src.revision[:7], dump_to)

    max_workers = cfg.max_workers
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            hfhub.snapshot_download(
                repo_id=src.repo_id,
                repo_type="dataset",
                revision=src.revision,
                local_dir=str(dump_to),
                allow_patterns=list(src.allow_patterns) if src.allow_patterns else None,
                max_workers=max_workers,
            )
            logger.info("Download complete: '%s'.", dump_to)
            return
        except (hfhub.errors.HfHubHTTPError, requests.RequestException) as err:
            if not is_transient(err) or attempt == cfg.max_attempts:
                raise
            delay = min(cfg.sleep_s * 2 ** (attempt - 1), 3600.0) * random.uniform(
                0.8, 1.2
            )
            max_workers = 1
            logger.warning(
                "Attempt %d/%d failed (%s). Retrying in %ds with 1 worker.",
                attempt,
                cfg.max_attempts,
                err.__class__.__name__,
                delay,
            )
            time.sleep(delay)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    main(tyro.cli(Config))
