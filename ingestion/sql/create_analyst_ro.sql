-- Creates (or refreshes) the read-only role the agent queries the warehouse with.
--
--   analyst_ro  : LOGIN, SELECT on schema `marts` only, statement_timeout = 10s,
--                 read-only transactions, no access to raw / staging / intermediate.
--
-- Idempotent: safe to run any number of times, before or after the marts exist.
-- Must run as a role that may CREATE ROLE (the compose admin user `ta_admin` can).
--
-- Parameters arrive as custom settings so the same file works from Python and from psql:
--   ta.analyst_ro_user      default 'analyst_ro'
--   ta.analyst_ro_password  default 'change-me-too'   (env ANALYST_RO_PASSWORD upstream)
-- psql:  PGOPTIONS="-c ta.analyst_ro_password=secret" psql -d trusted_analyst -f create_analyst_ro.sql

do $ro$
declare
    ro_user text := coalesce(nullif(current_setting('ta.analyst_ro_user', true), ''), 'analyst_ro');
    ro_pass text := coalesce(nullif(current_setting('ta.analyst_ro_password', true), ''), 'change-me-too');
    owner_role text := current_user;
    s text;
begin
    -- 1. role -----------------------------------------------------------------------------
    if not exists (select 1 from pg_roles where rolname = ro_user) then
        execute format('create role %I login password %L nosuperuser nocreatedb nocreaterole noinherit', ro_user, ro_pass);
    else
        execute format('alter role %I login password %L nosuperuser nocreatedb nocreaterole noinherit', ro_user, ro_pass);
    end if;

    -- 2. guard rails that follow the role everywhere ----------------------------------------
    execute format('alter role %I set statement_timeout = %L', ro_user, '10s');
    execute format('alter role %I set default_transaction_read_only = on', ro_user);
    execute format('alter role %I set search_path = marts', ro_user);

    -- 3. connect, and marts (only) ----------------------------------------------------------
    execute format('grant connect on database %I to %I', current_database(), ro_user);
    create schema if not exists marts;
    execute format('grant usage on schema marts to %I', ro_user);
    execute format('grant select on all tables in schema marts to %I', ro_user);
    -- tables later created by the owner (dbt runs as the owner) are readable automatically
    execute format(
        'alter default privileges for role %I in schema marts grant select on tables to %I',
        owner_role, ro_user
    );

    -- 4. nothing anywhere else ----------------------------------------------------------------
    foreach s in array array['raw', 'staging', 'intermediate'] loop
        if exists (select 1 from pg_namespace where nspname = s) then
            execute format('revoke all on all tables in schema %I from %I', s, ro_user);
            execute format('revoke all on schema %I from %I', s, ro_user);
        end if;
    end loop;
end
$ro$;
