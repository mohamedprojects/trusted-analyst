-- fct_orders money columns must reconcile with the order lines they summarise
with from_items as (

    select
        order_id,
        count(*) as item_count,
        sum(price) as items_value,
        sum(freight_value) as freight_value
    from {{ ref('fct_order_items') }}
    group by order_id

)

select
    orders.order_id,
    orders.item_count,
    from_items.item_count as item_count_from_items,
    orders.items_value,
    from_items.items_value as items_value_from_items
from {{ ref('fct_orders') }} as orders
left join from_items
    on orders.order_id = from_items.order_id
where orders.item_count != coalesce(from_items.item_count, 0)
   or abs(orders.items_value - coalesce(from_items.items_value, 0)) > 0.005
   or abs(orders.freight_value - coalesce(from_items.freight_value, 0)) > 0.005
