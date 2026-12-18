with source as (

    select * from {{ source('raw', 'order_reviews') }}

),

typed as (

    select
        trim(review_id) as review_id,
        trim(order_id) as order_id,
        trim(review_score)::numeric::integer as review_score,
        nullif(trim(review_comment_title), '') as review_comment_title,
        nullif(trim(review_comment_message), '') as review_comment_message,
        nullif(trim(review_creation_date), '')::timestamp as review_created_at,
        nullif(trim(review_answer_timestamp), '')::timestamp as review_answered_at
    from source

),

-- review_id is NOT unique in Olist (one id can cover several orders) and a few
-- (review_id, order_id) pairs appear twice with different answer timestamps.
-- Keep the latest answer per pair so review_key is a true primary key.
deduplicated as (

    select
        *,
        row_number() over (
            partition by review_id, order_id
            order by review_answered_at desc nulls last, review_created_at desc nulls last
        ) as _row_number
    from typed

)

select
    review_id || '-' || order_id as review_key,
    review_id,
    order_id,
    review_score,
    review_comment_title,
    review_comment_message,
    review_created_at,
    review_answered_at
from deduplicated
where _row_number = 1
