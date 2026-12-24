-- Grain: one row per Portuguese category name, with its English translation.
with source as (

    select * from {{ source('raw', 'product_category_name_translation') }}

),

renamed as (

    select
        -- same cleaning as in stg_olist__products, otherwise the join between them would miss rows
        lower(trim(product_category_name)) as product_category_name,
        lower(trim(product_category_name_english)) as product_category_name_english
    from source

)

select * from renamed
