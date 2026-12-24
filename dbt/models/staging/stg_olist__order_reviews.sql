-- Grain: one row per (review_id, order_id).
with source as (

    select * from {{ source('raw', 'order_reviews') }}

),

typed as (

    select
        trim(review_id) as review_id,
        trim(order_id) as order_id,
        trim(review_score)::numeric::integer as review_score,
        -- most optional text is empty: null means "no comment written"
        nullif(trim(review_comment_title), '') as review_comment_title,
        nullif(trim(review_comment_message), '') as review_comment_message,
        nullif(trim(review_creation_date), '')::timestamp as review_created_at,
        nullif(trim(review_answer_timestamp), '')::timestamp as review_answered_at
    from source

),

-- review_id is NOT unique in Olist (one id can cover several orders), so the key is the pair
-- (review_id, order_id). The current files contain no repeated pair; if a future load does, keep
-- only the latest answer so review_key stays a true primary key.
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
