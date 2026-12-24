-- Grain: one row per order line, with the date and flags of its order.
-- Rule: many items join to one order, so this join cannot create extra rows.
with items as (

    select * from {{ ref('stg_olist__order_items') }}

),

orders as (

    select * from {{ ref('int_orders__enriched') }}

)

select
    items.order_item_key,
    items.order_id,
    items.order_item_id,
    items.product_id,
    items.seller_id,
    orders.order_date,
    items.shipping_limit_at,
    items.price,
    items.freight_value,
    -- copied from the order, never recomputed here, so both levels always agree
    orders.is_valid_order,
    orders.is_delivered,
    orders.is_delivered_on_time
from items
left join orders
    on items.order_id = orders.order_id
