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
left join orders
    on payments.order_id = orders.order_id
