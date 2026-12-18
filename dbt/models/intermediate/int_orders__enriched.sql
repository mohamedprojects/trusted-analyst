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
        customers.customer_key,
        customers.customer_state,
        customers.customer_city,
        orders.order_status,
        orders.order_purchased_at,
        orders.order_approved_at,
        orders.order_delivered_carrier_at,
        orders.order_delivered_customer_at,
        orders.order_estimated_delivery_at,
        orders.order_purchased_at::date as order_date,
        coalesce(item_totals.item_count, 0) as item_count,
        coalesce(item_totals.items_value, 0) as items_value,
        coalesce(item_totals.freight_value, 0) as freight_value,
        coalesce(payment_totals.payment_value, 0) as payment_value,
        coalesce(payment_totals.payment_count, 0) as payment_count,
        payment_totals.primary_payment_type
    from orders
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
        items_value + freight_value as order_value,
        order_status not in (
            {%- for status in var('invalid_order_statuses') %}
            '{{ status }}'{{ ',' if not loop.last }}
            {%- endfor %}
        ) as is_valid_order,
        (order_status = 'delivered' and order_delivered_customer_at is not null) as is_delivered
    from joined

)

select
    *,
    -- null (not false) while an order is undelivered: "not on time" would be a lie
    case
        when is_delivered and order_estimated_delivery_at is not null
            then order_delivered_customer_at::date <= order_estimated_delivery_at::date
    end as is_delivered_on_time,
    case
        when is_delivered
            then round(
                (extract(epoch from (order_delivered_customer_at - order_purchased_at)) / 86400.0)::numeric,
                2
            )
    end as delivery_days
from flagged
