-- Grain: one row per seller. Same cleaning rules as stg_olist__customers.
with source as (

    select * from {{ source('raw', 'sellers') }}

),

renamed as (

    select
        trim(seller_id) as seller_id,
        -- keep 5 characters so a leading zero is never lost
        lpad(trim(seller_zip_code_prefix), 5, '0') as seller_zip_code_prefix,
        lower(trim(seller_city)) as seller_city,
        upper(trim(seller_state)) as seller_state
    from source

)

select * from renamed
