with payments as (

    select * from {{ ref('stg_olist__order_payments') }}

),

ranked as (

    select
        *,
        -- the payment method that carried the most money; ties go to the first installment
        row_number() over (
            partition by order_id
            order by payment_value desc nulls last, payment_sequential
        ) as payment_rank
    from payments

),

totals as (

    select
        order_id,
        count(*) as payment_count,
        sum(payment_value) as payment_value
    from payments
    group by order_id

)

select
    totals.order_id,
    totals.payment_count,
    totals.payment_value,
    ranked.payment_type as primary_payment_type
from totals
inner join ranked
    on totals.order_id = ranked.order_id
    and ranked.payment_rank = 1
