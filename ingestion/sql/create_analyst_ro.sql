-- Creates (or refreshes) the read-only role the agent queries the warehouse with.
--
--   analyst_ro  : LOGIN, SELECT on schema `marts` only, no access to raw / staging /
--                 intermediate / public, no TEMP. CONNECT is granted on this database; other
--                 databases on the server are left untouched (PUBLIC may still connect there).
--
-- WHAT IS ENFORCED AND WHAT IS NOT
--   Enforced by privileges (the role cannot change these): SELECT on marts and nothing else;
--   no CREATE anywhere, no TEMP tables, no INSERT/UPDATE/DELETE, no other schemas.
--   Enforced by a superuser-only role setting: temp_file_limit = 1GB.
--   NOT enforced: statement_timeout = 10s and default_transaction_read_only = on are role
--   *defaults*. A session can override them (`set statement_timeout = 0`,
--   `select set_config(...)`). Real enforcement of timeout/read-only belongs to the SQL
--   executor (per query: `set transaction read only; set local statement_timeout`) plus the
--   guardrail denylist (set_config, pg_sleep, current_setting, dblink, ...).
--
-- Idempotent: safe to run any number of times, before or after the marts exist.
-- Must run as a role that may CREATE ROLE (the compose admin user `ta_admin` can).
-- Only the current database is touched; other databases on the server are left alone.
--
-- Parameters arrive as custom settings so the same file works from Python and from psql:
--   ta.analyst_ro_user      optional, default 'analyst_ro'
--   ta.analyst_ro_password  REQUIRED (the script raises when it is empty)
-- psql:  PGOPTIONS="-c ta.analyst_ro_password=secret" psql -d trusted_analyst -f create_analyst_ro.sql
--
-- Error handling: statements that carry the password are wrapped so a failure reports only the
-- role name and SQLSTATE, never the statement text (which would leak the password via CONTEXT).

do $ro$
declare
    ro_user text := coalesce(nullif(current_setting('ta.analyst_ro_user', true), ''), 'analyst_ro');
    ro_pass text := nullif(current_setting('ta.analyst_ro_password', true), '');
    owner_role text := current_user;
    s text;
begin
    if ro_pass is null then
        raise exception 'ta.analyst_ro_password must be set (ANALYST_RO_PASSWORD)';
    end if;

    -- 1. role -----------------------------------------------------------------------------
    begin
        if not exists (select 1 from pg_roles where rolname = ro_user) then
            execute format('create role %I login password %L nosuperuser nocreatedb nocreaterole noinherit', ro_user, ro_pass);
        else
            execute format('alter role %I login password %L nosuperuser nocreatedb nocreaterole noinherit', ro_user, ro_pass);
        end if;
    exception when others then
        raise exception 'creating/altering role % failed (sqlstate %)', ro_user, sqlstate;
    end;

    -- 2. defaults that follow the role (overridable by the session; see header) ---------------
    execute format('alter role %I set statement_timeout = %L', ro_user, '10s');
    execute format('alter role %I set default_transaction_read_only = on', ro_user);
    execute format('alter role %I set search_path = marts', ro_user);
    -- temp_file_limit is superuser-only (PGC_SUSET): the role cannot override it, so this one IS
    -- enforced. Caps on-disk spill (sorts/hashes/CTEs) per session to 1 GB.
    execute format('alter role %I set temp_file_limit = %L', ro_user, '1GB');

    -- 3. database access: explicit CONNECT, no TEMP ---------------------------------------------
    execute format('revoke connect, temporary on database %I from public', current_database());
    execute format('grant connect on database %I to %I', current_database(), ro_user);
    execute format('grant connect on database %I to %I', current_database(), owner_role);
    execute format('revoke temporary on database %I from %I', current_database(), ro_user);

    -- 4. marts (only) -------------------------------------------------------------------------
    create schema if not exists marts;
    execute format('grant usage on schema marts to %I', ro_user);
    execute format('grant select on all tables in schema marts to %I', ro_user);
    -- tables later created by the owner (dbt runs as the owner) are readable automatically
    execute format(
        'alter default privileges for role %I in schema marts grant select on tables to %I',
        owner_role, ro_user
    );

    -- 5. nothing anywhere else ----------------------------------------------------------------
    foreach s in array array['raw', 'staging', 'intermediate'] loop
        if exists (select 1 from pg_namespace where nspname = s) then
            execute format('revoke all on all tables in schema %I from %I', s, ro_user);
            execute format('revoke all on schema %I from %I', s, ro_user);
        end if;
    end loop;
    -- public schema: USAGE stays (Postgres default) but CREATE is revoked explicitly
    execute format('revoke create on schema public from %I', ro_user);
end
$ro$;
