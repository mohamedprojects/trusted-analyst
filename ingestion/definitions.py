"""Dagster entry point: `dagster dev -m ingestion.definitions`."""

from __future__ import annotations

from dagster import Definitions, define_asset_job, in_process_executor

from ingestion.assets import ALL_ASSETS

load_olist_job = define_asset_job("load_olist", selection="*", description="Load Olist into raw.")

# in-process: nine small COPY loads, no benefit from spawning processes, and it keeps the
# run deterministic on Windows.
defs = Definitions(assets=ALL_ASSETS, jobs=[load_olist_job], executor=in_process_executor)
