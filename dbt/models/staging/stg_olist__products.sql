-- Grain: one row per product. Products without a category are kept, with a null category.
with source as (

    select * from {{ source('raw', 'products') }}

),

renamed as (

    select
        trim(product_id) as product_id,
        nullif(lower(trim(product_category_name)), '') as product_category_name,
        -- "lenght" is a typo in the source files: read it as is, expose the correct spelling
        nullif(trim(product_name_lenght), '')::numeric::integer as product_name_length,
        nullif(trim(product_description_lenght), '')::numeric::integer as product_description_length,
        nullif(trim(product_photos_qty), '')::numeric::integer as product_photos_qty,
        nullif(trim(product_weight_g), '')::numeric::integer as product_weight_g,
        nullif(trim(product_length_cm), '')::numeric::integer as product_length_cm,
        nullif(trim(product_height_cm), '')::numeric::integer as product_height_cm,
        nullif(trim(product_width_cm), '')::numeric::integer as product_width_cm
    from source

)

select * from renamed
