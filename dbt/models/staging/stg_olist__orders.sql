-- Grain: one row per order, in any status (canceled orders are kept here and flagged later).
-- Raw columns are all text, so this is where they get real types.
with source as (

    select * from {{ source('raw', 'orders') }}

),

renamed as (

    select
        trim(order_id) as order_id,
        trim(customer_id) as customer_id,
        -- lower case, because later rules compare the status with fixed values such as 'delivered'
        lower(trim(order_status)) as order_status,
        -- an empty string means "has not happened": turn it into null, then cast to a timestamp
        nullif(trim(order_purchase_timestamp), '')::timestamp as order_purchased_at,
        nullif(trim(order_approved_at), '')::timestamp as order_approved_at,
        nullif(trim(order_delivered_carrier_date), '')::timestamp as order_delivered_carrier_at,
        nullif(trim(order_delivered_customer_date), '')::timestamp as order_delivered_customer_at,
        nullif(trim(order_estimated_delivery_date), '')::timestamp as order_estimated_delivery_at
    from source

)

select * from renamed
