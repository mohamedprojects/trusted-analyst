with source as (

    select * from {{ source('raw', 'orders') }}

),

renamed as (

    select
        trim(order_id) as order_id,
        trim(customer_id) as customer_id,
        lower(trim(order_status)) as order_status,
        nullif(trim(order_purchase_timestamp), '')::timestamp as order_purchased_at,
        nullif(trim(order_approved_at), '')::timestamp as order_approved_at,
        nullif(trim(order_delivered_carrier_date), '')::timestamp as order_delivered_carrier_at,
        nullif(trim(order_delivered_customer_date), '')::timestamp as order_delivered_customer_at,
        nullif(trim(order_estimated_delivery_date), '')::timestamp as order_estimated_delivery_at
    from source

)

select * from renamed
