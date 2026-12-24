-- Grain: one row per order that has at least one item.
-- Rule (avoid fan-out): an order can have several items AND several payments. Joining the two
-- directly repeats each item once per payment and inflates revenue, so each side is summed to one
-- row per order before anything is joined.
with items as (

    select * from {{ ref('stg_olist__order_items') }}

)

select
    order_id,
    count(*) as item_count,
    -- freight is kept apart from item prices: GMV excludes freight
    sum(price) as items_value,
    sum(freight_value) as freight_value
from items
group by order_id
