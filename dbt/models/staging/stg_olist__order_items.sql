with source as (

    select * from {{ source('raw', 'order_items') }}

),

renamed as (

    select
        trim(order_id) || '-' || trim(order_item_id) as order_item_key,
        trim(order_id) as order_id,
        trim(order_item_id)::numeric::integer as order_item_id,
        trim(product_id) as product_id,
        trim(seller_id) as seller_id,
        nullif(trim(shipping_limit_date), '')::timestamp as shipping_limit_at,
        nullif(trim(price), '')::numeric(12, 2) as price,
        nullif(trim(freight_value), '')::numeric(12, 2) as freight_value
    from source

)

select * from renamed
