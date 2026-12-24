-- Grain: one row per order line. Buying the same product twice gives two lines.
with source as (

    select * from {{ source('raw', 'order_items') }}

),

renamed as (

    select
        -- order_item_id restarts at 1 in every order, so the key needs both columns
        trim(order_id) || '-' || trim(order_item_id) as order_item_key,
        trim(order_id) as order_id,
        trim(order_item_id)::numeric::integer as order_item_id,
        trim(product_id) as product_id,
        trim(seller_id) as seller_id,
        nullif(trim(shipping_limit_date), '')::timestamp as shipping_limit_at,
        -- money is numeric, never float: float sums drift by small amounts
        nullif(trim(price), '')::numeric(12, 2) as price,
        nullif(trim(freight_value), '')::numeric(12, 2) as freight_value
    from source

)

select * from renamed
