with source as (

    select * from {{ source('raw', 'customers') }}

),

renamed as (

    select
        trim(customer_id) as customer_id,
        trim(customer_unique_id) as customer_unique_id,
        -- the pseudonymous person key exposed in marts; the raw unique id stays in staging only
        md5(trim(customer_unique_id)) as customer_key,
        lpad(trim(customer_zip_code_prefix), 5, '0') as customer_zip_code_prefix,
        lower(trim(customer_city)) as customer_city,
        upper(trim(customer_state)) as customer_state
    from source

)

select * from renamed
