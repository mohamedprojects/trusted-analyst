select
    customer_key,
    customer_city,
    customer_state,
    first_order_date,
    last_order_date,
    order_count,
    order_count > 1 as is_repeat_customer
from {{ ref('int_customers__history') }}
