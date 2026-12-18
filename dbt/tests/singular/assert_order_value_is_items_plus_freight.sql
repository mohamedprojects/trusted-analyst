-- order_value must equal items_value + freight_value on every order
select order_id, order_value, items_value, freight_value
from {{ ref('fct_orders') }}
where abs(order_value - (items_value + freight_value)) > 0.005
