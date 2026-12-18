{#
  Belt and braces next to the role's default privileges: after every run, make sure the
  read-only role can SELECT every table in `marts`. A no-op when the role does not exist yet
  (e.g. dbt run before the ingestion step created it).
#}
{% macro grant_marts_to_analyst_ro() %}
    {% if execute %}
        {% set role = env_var('ANALYST_RO_USER', 'analyst_ro') %}
        {% set check %}select count(*) from pg_roles where rolname = '{{ role }}'{% endset %}
        {% set exists = run_query(check).columns[0].values()[0] %}
        {% if exists | int > 0 %}
            {% do run_query('grant usage on schema marts to ' ~ role) %}
            {% do run_query('grant select on all tables in schema marts to ' ~ role) %}
            {{ log('granted select on marts to ' ~ role, info=True) }}
        {% endif %}
    {% endif %}
{% endmacro %}
