-- Grain: one row per person. Exposes the hashed customer_key only: raw customer ids and zip codes must
-- never reach marts, because the AI agent can read this schema.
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
    -- repeat customer: more than one valid order
    valid_order_count > 1 as is_repeat_customer
from history
