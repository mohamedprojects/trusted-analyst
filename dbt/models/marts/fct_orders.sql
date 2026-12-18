with orders as (

    select * from {{ ref('int_orders__enriched') }}

)

select
    order_id,
    customer_key,
    customer_state,
    customer_city,
    order_status,
    order_purchased_at,
    order_approved_at,
    order_delivered_carrier_at,
    order_delivered_customer_at,
    order_estimated_delivery_at,
    order_date,
    item_count,
    items_value,
    freight_value,
    order_value,
    payment_value,
    is_delivered,
    is_delivered_on_time,
    delivery_days,
    -- extras beyond the contract
    is_valid_order,
    primary_payment_type
from orders
