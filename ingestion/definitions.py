"""Dagster entry point: `dagster dev -m ingestion.definitions`."""

from __future__ import annotations

from dagster import Definitions, define_asset_job

from ingestion.assets import ALL_ASSETS

load_olist_job = define_asset_job("load_olist", selection="*", description="Load Olist into raw.")

defs = Definitions(assets=ALL_ASSETS, jobs=[load_olist_job])
