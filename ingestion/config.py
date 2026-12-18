"""Ingestion settings: where the CSVs live, optional Kaggle credentials, warehouse DSN.

Warehouse connection details come from `trusted_analyst.config.Settings` (single source of truth
for POSTGRES_* variables); this module only adds the ingestion-specific knobs.
"""

from __future__ import annotations

from pathlib import Path

from psycopg.conninfo import make_conninfo
from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from trusted_analyst.config import get_settings

SAMPLE_DIR = Path(__file__).parent / "sample" / "olist"
KAGGLE_DATASET = "olistbr/brazilian-ecommerce"


class IngestionSettings(BaseSettings):
    """Environment-driven knobs (`OLIST_*`, `KAGGLE_*`)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    olist_data_dir: Path = Path("data/raw/olist")
    """Directory holding the nine Olist CSVs (default `data/raw/olist`)."""

    olist_allow_sample_fallback: bool = True
    """When no real CSVs and no Kaggle credentials exist, load the committed synthetic sample
    instead of failing. Set to false to require the real data (e.g. for a production run)."""

    kaggle_username: str = ""
    kaggle_key: SecretStr = SecretStr("")

    @property
    def kaggle_configured(self) -> bool:
        return bool(self.kaggle_username) and bool(self.kaggle_key.get_secret_value())


class WarehouseConfig(BaseModel):
    """Connection parameters for the admin (owner) role used for loading."""

    model_config = ConfigDict(frozen=True)

    host: str
    port: int
    dbname: str
    user: str
    password: SecretStr
    analyst_ro_user: str
    analyst_ro_password: SecretStr

    def conninfo(self) -> str:
        return make_conninfo(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password.get_secret_value(),
        )


def warehouse_config() -> WarehouseConfig:
    s = get_settings()
    return WarehouseConfig(
        host=s.postgres_host,
        port=s.postgres_port,
        dbname=s.postgres_db,
        user=s.postgres_user,
        password=s.postgres_password,
        analyst_ro_user=s.analyst_ro_user,
        analyst_ro_password=s.analyst_ro_password,
    )
