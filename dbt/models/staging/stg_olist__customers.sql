-- Grain: one row per customer_id. Olist creates a new customer_id for every order, so this is
-- NOT one row per person; the person is customer_unique_id.
-- Rule: staging only cleans, types and renames. No joins, no business logic.
with source as (

    select * from {{ source('raw', 'customers') }}

),

renamed as (

    select
        trim(customer_id) as customer_id,
        trim(customer_unique_id) as customer_unique_id,
        -- the pseudonymous person key exposed in marts; the raw unique id stays in staging only
        md5(trim(customer_unique_id)) as customer_key,
        -- zip prefixes are codes, not numbers: keep 5 characters so a leading zero is never lost
        lpad(trim(customer_zip_code_prefix), 5, '0') as customer_zip_code_prefix,
        -- one spelling per place, so 'Sao Paulo' and 'sao paulo' group together
        lower(trim(customer_city)) as customer_city,
        upper(trim(customer_state)) as customer_state
    from source

)

select * from renamed
