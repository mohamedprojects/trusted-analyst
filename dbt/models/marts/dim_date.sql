-- Grain: one row per calendar day. Lists every day, even without orders, so a time series can show
-- gaps instead of skipping them. Also the time spine of the semantic layer.
with bounds as (

    select
        -- whole years covering purchase and estimated delivery dates
        date_trunc('year', min(least(order_purchased_at, order_estimated_delivery_at)))::date as first_day,
        (date_trunc('year', max(greatest(order_purchased_at, order_estimated_delivery_at)))
            + interval '1 year - 1 day')::date as last_day
    from {{ ref('stg_olist__orders') }}

),

spine as (

    select generate_series(first_day, last_day, interval '1 day')::date as date_day
    from bounds

)

select
    date_day,
    extract(year from date_day)::integer as year,
    extract(quarter from date_day)::integer as quarter,
    extract(month from date_day)::integer as month,
    -- to_char pads names with spaces, so trim them
    trim(to_char(date_day, 'Month')) as month_name,
    -- ISO week and weekday: weeks start on Monday (1 = Monday, 7 = Sunday)
    extract(week from date_day)::integer as week_of_year,
    extract(isodow from date_day)::integer as day_of_week,
    trim(to_char(date_day, 'Day')) as day_name,
    extract(isodow from date_day) in (6, 7) as is_weekend
from spine
