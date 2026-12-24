-- Grain: one row per order line. Main table for revenue: GMV = sum(price) where is_valid_order.
-- Use it (not fct_orders) to split revenue by product or seller.
with items as (

    select * from {{ ref('int_order_items__enriched') }}

)

select
    order_item_key,
    order_id,
    order_item_id,
    product_id,
    seller_id,
    order_date,
    shipping_limit_at,
    price,
    freight_value,
    -- extras beyond the contract: order-level flags copied down so item-grain metrics
    -- (GMV by seller / category) need no join back to fct_orders
    is_valid_order,
    is_delivered,
    is_delivered_on_time
from items
