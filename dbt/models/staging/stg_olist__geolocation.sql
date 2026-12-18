with source as (

    select * from {{ source('raw', 'geolocation') }}

),

renamed as (

    select
        lpad(trim(geolocation_zip_code_prefix), 5, '0') as geolocation_zip_code_prefix,
        nullif(trim(geolocation_lat), '')::double precision as geolocation_lat,
        nullif(trim(geolocation_lng), '')::double precision as geolocation_lng,
        lower(trim(geolocation_city)) as geolocation_city,
        upper(trim(geolocation_state)) as geolocation_state
    from source

)

select * from renamed
