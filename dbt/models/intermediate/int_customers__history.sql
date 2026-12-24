-- Grain: one row per person (customer_key) who placed at least one order.
with orders as (

    select * from {{ ref('int_orders__enriched') }}

),

ranked as (

    select
        *,
        -- newest order first; order_id breaks ties so every rebuild gives the same result
        row_number() over (
            partition by customer_key
            order by order_purchased_at desc, order_id
        ) as recency_rank
    from orders
    where customer_key is not null

),

history as (

    select
        customer_key,
        min(order_date) as first_order_date,
        max(order_date) as last_order_date,
        -- all orders in any status; valid orders are counted separately on the next line
        count(*) as order_count,
        count(*) filter (where is_valid_order) as valid_order_count
    from ranked
    group by customer_key

),

-- a few people ordered from several cities: use the address of their latest order
latest as (

    select customer_key, customer_city, customer_state
    from ranked
    where recency_rank = 1

)

select
    history.customer_key,
    latest.customer_city,
    latest.customer_state,
    history.first_order_date,
    history.last_order_date,
    history.order_count,
    history.valid_order_count
from history
inner join latest
    on history.customer_key = latest.customer_key
