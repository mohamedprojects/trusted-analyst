-- Grain: one row per payment, for orders in any status.
-- Payment totals differ from GMV: they include freight and canceled orders.
-- Do not join this table directly to fct_order_items: it would repeat rows (fan-out).
with payments as (

    select * from {{ ref('stg_olist__order_payments') }}

),

orders as (

    select order_id, order_date from {{ ref('int_orders__enriched') }}

)

select
    payments.payment_key,
    payments.order_id,
    orders.order_date,
    payments.payment_sequential,
    payments.payment_type,
    payments.payment_installments,
    payments.payment_value
from payments
-- adds the purchase date only; many payments join to one order, so no extra rows
left join orders
    on payments.order_id = orders.order_id
