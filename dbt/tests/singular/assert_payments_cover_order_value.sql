{{ config(severity='warn') }}
-- Warn when a valid order's payments differ from its order value by more than 1 BRL
-- (vouchers and rounding cause small gaps in the real data; large gaps deserve a look).
select order_id, order_value, payment_value
from {{ ref('fct_orders') }}
where is_valid_order
  and item_count > 0
  and abs(payment_value - order_value) > 1.0
