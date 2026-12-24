-- Grain: one row per order that has at least one payment.
-- Same fan-out rule as int_orders__item_totals: sum to one row per order before joining.
with payments as (

    select * from {{ ref('stg_olist__order_payments') }}

),

ranked as (

    select
        *,
        -- the payment method that carried the most money; ties go to the first payment
        row_number() over (
            partition by order_id
            order by payment_value desc nulls last, payment_sequential
        ) as payment_rank
    from payments

),

totals as (

    select
        order_id,
        sum(payment_value) as payment_value
    from payments
    group by order_id

)

select
    totals.order_id,
    totals.payment_value,
    ranked.payment_type as primary_payment_type
from totals
inner join ranked
    on totals.order_id = ranked.order_id
    -- exactly one payment type per order, so the join cannot multiply rows
    and ranked.payment_rank = 1
