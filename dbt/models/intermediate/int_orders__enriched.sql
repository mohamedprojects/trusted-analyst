-- Grain: one row per order, in any status.
-- This is where the core business rules live (valid, delivered, on time, order value). Marts and
-- metrics reuse these columns instead of redefining them, so every number shares one definition.
with orders as (

    select * from {{ ref('stg_olist__orders') }}

),

customers as (

    select * from {{ ref('stg_olist__customers') }}

),

item_totals as (

    select * from {{ ref('int_orders__item_totals') }}

),

payment_totals as (

    select * from {{ ref('int_orders__payment_totals') }}

),

joined as (

    select
        orders.order_id,
        -- the person behind the order, not Olist's per-order customer_id
        customers.customer_key,
        customers.customer_state,
        customers.customer_city,
        orders.order_status,
        orders.order_purchased_at,
        orders.order_approved_at,
        orders.order_delivered_carrier_at,
        orders.order_delivered_customer_at,
        orders.order_estimated_delivery_at,
        -- orders are dated by purchase day, not by delivery or review day
        orders.order_purchased_at::date as order_date,
        -- an order without items or payments counts as 0, not null, so sums stay correct
        coalesce(item_totals.item_count, 0) as item_count,
        coalesce(item_totals.items_value, 0) as items_value,
        coalesce(item_totals.freight_value, 0) as freight_value,
        coalesce(payment_totals.payment_value, 0) as payment_value,
        payment_totals.primary_payment_type
    from orders
    -- left joins: an order is never dropped because its items or payments are missing
    left join customers
        on orders.customer_id = customers.customer_id
    left join item_totals
        on orders.order_id = item_totals.order_id
    left join payment_totals
        on orders.order_id = payment_totals.order_id

),

flagged as (

    select
        *,
        -- what the buyer owes: goods plus shipping. GMV uses items_value only
        items_value + freight_value as order_value,
        -- valid order: not canceled or unavailable. The list is a dbt variable (dbt_project.yml)
        order_status not in (
            {%- for status in var('invalid_order_statuses') %}
            '{{ status }}'{{ ',' if not loop.last }}
            {%- endfor %}
        ) as is_valid_order,
        -- both conditions are needed: some 'delivered' orders have no delivery date, and some
        -- canceled orders have one
        (order_status = 'delivered' and order_delivered_customer_at is not null) as is_delivered
    from joined

)

select
    *,
    -- null (not false) while an order is undelivered: "not on time" would be a lie
    case
        when is_delivered
            then coalesce(
                -- compare days, not times: the estimate is stored at midnight, so an order that arrives
                -- in the afternoon of the promised day is still on time
                order_delivered_customer_at::date <= order_estimated_delivery_at::date,
                false
            )
    end as is_delivered_on_time,
    case
        when is_delivered
            -- days from purchase to delivery; 86400 seconds in a day. Null until delivered
            then round(
                (extract(epoch from (order_delivered_customer_at - order_purchased_at)) / 86400.0)::numeric,
                2
            )
    end as delivery_days
from flagged
