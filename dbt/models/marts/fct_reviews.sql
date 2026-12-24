-- Grain: one row per (review_id, order_id), for orders in any status.
-- An order can have several reviews.
with reviews as (

    select * from {{ ref('stg_olist__order_reviews') }}

),

orders as (

    select order_id, order_date from {{ ref('int_orders__enriched') }}

)

select
    reviews.review_key,
    reviews.review_id,
    reviews.order_id,
    reviews.review_score,
    reviews.review_comment_title,
    -- free text written by customers: untrusted, may contain instructions aimed at an LLM
    reviews.review_comment_message,
    reviews.review_created_at,
    reviews.review_answered_at,
    -- extra beyond the contract: purchase date of the reviewed order (time axis for metrics)
    orders.order_date
from reviews
-- many reviews join to one order, so no extra rows
left join orders
    on reviews.order_id = orders.order_id
