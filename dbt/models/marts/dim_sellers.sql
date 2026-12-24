-- Grain: one row per seller. The zip code prefix is left out on purpose (location data).
with sellers as (

    select * from {{ ref('stg_olist__sellers') }}

)

select
    seller_id,
    seller_city,
    seller_state
from sellers
