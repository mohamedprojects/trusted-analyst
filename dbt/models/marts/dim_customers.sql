with history as (

    select * from {{ ref('int_customers__history') }}

)

select
    customer_key,
    customer_city,
    customer_state,
    first_order_date,
    last_order_date,
    order_count,
    -- extras beyond the contract: canceled/unavailable orders never count as repeat purchases
    valid_order_count,
    valid_order_count > 1 as is_repeat_customer
from history
