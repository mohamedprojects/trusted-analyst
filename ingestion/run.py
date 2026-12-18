"""Plain entry point used by `make data`: materialise every ingestion asset in-process.

uv run python -m ingestion.run
"""

from __future__ import annotations

import logging
import sys
import warnings

from ingestion.definitions import defs


def main() -> int:
    warnings.filterwarnings("ignore", message=".*currently in beta.*")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("ingestion").setLevel(logging.INFO)
    # execute_in_process: single process, in-memory IO, no executor races.
    result = defs.resolve_implicit_global_asset_job_def().execute_in_process(
        raise_on_error=False,
        run_config={"loggers": {"console": {"config": {"log_level": "WARNING"}}}},
    )
    for event in result.get_asset_materialization_events():
        mat = event.step_materialization_data.materialization
        rows = mat.metadata.get("row_count")
        suffix = f" ({rows.value} rows)" if rows is not None else ""
        sys.stdout.write(f"materialized {mat.asset_key.to_user_string()}{suffix}\n")
    if not result.success:
        sys.stderr.write("ingestion FAILED\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
