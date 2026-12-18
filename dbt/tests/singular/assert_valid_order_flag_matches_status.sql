-- is_valid_order is false exactly for the statuses in var('invalid_order_statuses')
select order_id, order_status, is_valid_order
from {{ ref('fct_orders') }}
where is_valid_order = (order_status in (
    {%- for status in var('invalid_order_statuses') %}'{{ status }}'{{ ',' if not loop.last }}{% endfor -%}
))
