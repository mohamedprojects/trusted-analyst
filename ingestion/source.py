"""Locate the Olist CSVs: local directory, Kaggle download, or the committed sample."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ingestion.config import KAGGLE_DATASET, SAMPLE_DIR, IngestionSettings
from ingestion.olist import OLIST_TABLES

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

log = logging.getLogger(__name__)


class SourceKind(StrEnum):
    LOCAL = "local"  # CSVs already in OLIST_DATA_DIR
    KAGGLE = "kaggle"  # downloaded into OLIST_DATA_DIR with the Kaggle API
    SAMPLE = "sample"  # synthetic stand-in committed to the repo (CI, offline demos)


class DataSourceError(RuntimeError):
    """The CSVs cannot be found and there is no allowed way to obtain them."""


@dataclass(frozen=True, slots=True)
class DataSource:
    directory: Path
    kind: SourceKind

    def path_for(self, file_name: str) -> Path:
        return self.directory / file_name


def missing_files(directory: Path) -> list[str]:
    """File names from the Olist set that are absent from `directory`."""
    return [t.file_name for t in OLIST_TABLES if not (directory / t.file_name).is_file()]


def kaggle_download(directory: Path, settings: IngestionSettings) -> None:
    """Download and unzip the dataset with the Kaggle API (needs KAGGLE_USERNAME/KAGGLE_KEY)."""
    import os

    # The kaggle package reads credentials from the environment on authenticate().
    os.environ["KAGGLE_USERNAME"] = settings.kaggle_username
    os.environ["KAGGLE_KEY"] = settings.kaggle_key.get_secret_value()
    from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-untyped,unused-ignore]

    api = KaggleApi()
    api.authenticate()
    directory.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s from Kaggle into %s", KAGGLE_DATASET, directory)
    api.dataset_download_files(KAGGLE_DATASET, path=str(directory), unzip=True, quiet=True)


def resolve_source(
    settings: IngestionSettings | None = None,
    *,
    downloader: Callable[[Path, IngestionSettings], None] = kaggle_download,
    warn: bool = True,
) -> DataSource:
    """Pick where the CSVs come from, in this order.

    1. all nine files already in `OLIST_DATA_DIR` -> LOCAL
    2. Kaggle credentials set -> download into `OLIST_DATA_DIR` -> KAGGLE
    3. `OLIST_ALLOW_SAMPLE_FALLBACK` (default true) -> committed synthetic sample -> SAMPLE
    4. otherwise raise `DataSourceError` with instructions
    """
    cfg = settings or IngestionSettings()
    directory = cfg.olist_data_dir

    if not missing_files(directory):
        return DataSource(directory, SourceKind.LOCAL)

    if cfg.kaggle_configured:
        downloader(directory, cfg)
        still_missing = missing_files(directory)
        if still_missing:
            raise DataSourceError(
                f"Kaggle download finished but {directory} lacks: {', '.join(still_missing)}"
            )
        return DataSource(directory, SourceKind.KAGGLE)

    if cfg.olist_allow_sample_fallback:
        (log.warning if warn else log.debug)(
            "Olist CSVs not found in %s and no Kaggle credentials: loading the SYNTHETIC SAMPLE "
            "from %s. Numbers produced from it are not real Olist numbers.",
            directory,
            SAMPLE_DIR,
        )
        return DataSource(SAMPLE_DIR, SourceKind.SAMPLE)

    raise DataSourceError(
        f"Olist CSVs missing from {directory} ({', '.join(missing_files(directory))}). "
        "Download them from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
        "into that folder, or set KAGGLE_USERNAME and KAGGLE_KEY."
    )
