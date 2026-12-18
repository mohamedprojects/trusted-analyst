with source as (

    select * from {{ source('raw', 'order_payments') }}

),

renamed as (

    select
        trim(order_id) || '-' || trim(payment_sequential) as payment_key,
        trim(order_id) as order_id,
        trim(payment_sequential)::numeric::integer as payment_sequential,
        lower(trim(payment_type)) as payment_type,
        nullif(trim(payment_installments), '')::numeric::integer as payment_installments,
        nullif(trim(payment_value), '')::numeric(12, 2) as payment_value
    from source

)

select * from renamed
