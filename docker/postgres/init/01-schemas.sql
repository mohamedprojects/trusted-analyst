-- Runs once, on first start of an empty data volume (docker-entrypoint-initdb.d).
-- Roles (analyst_ro) and table grants are owned by the dbt/ingestion layer.
create schema if not exists raw;
create schema if not exists staging;
create schema if not exists marts;
