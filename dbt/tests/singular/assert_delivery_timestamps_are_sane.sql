{{ config(severity='warn') }}
-- Real-world data quirk worth knowing about, not a build breaker: deliveries dated before purchase.
select order_id, order_purchased_at, order_delivered_customer_at
from {{ ref('fct_orders') }}
where order_delivered_customer_at < order_purchased_at
