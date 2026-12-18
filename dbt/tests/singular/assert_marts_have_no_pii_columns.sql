{# Fails (returns rows) if any mart exposes a column from the guardrail PII denylist
   (mirrors trusted_analyst.contracts.PII_COLUMN_DENYLIST). Runs after the marts are built. #}
{% set denylist = [
    'customer_unique_id',
    'customer_zip_code_prefix',
    'seller_zip_code_prefix',
    'geolocation_zip_code_prefix',
    'geolocation_lat',
    'geolocation_lng',
] %}

select table_name, column_name
from information_schema.columns
where table_schema = '{{ ref('dim_customers').schema }}'
  and lower(column_name) in (
      {%- for col in denylist %}'{{ col }}'{{ ',' if not loop.last }}{% endfor -%}
  )
