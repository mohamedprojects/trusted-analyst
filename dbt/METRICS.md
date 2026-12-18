# Metric definitions

Authoritative definitions for the semantic layer in `dbt/models/semantic/`. Evals, golden SQL and
the agent depend on these; change them only together with `metrics.yml` and the golden set.
All money is Brazilian reais (BRL).

## Vocabulary

| Term | Definition |
|---|---|
| **valid order** | `order_status` not in (`canceled`, `unavailable`). Column `is_valid_order` on `fct_orders` and `fct_order_items`; list lives in dbt var `invalid_order_statuses`. |
| **delivered order** | `order_status = 'delivered'` AND `order_delivered_customer_at` is not null. Column `is_delivered`. |
| **on time** | delivered AND `order_delivered_customer_at::date <= order_estimated_delivery_at::date` (day grain: the estimate is a midnight timestamp). Column `is_delivered_on_time`: true / false for delivered orders, **null** for undelivered ones. |
| **time attribution** | Every order-based metric is attributed to the **order purchase date** (`order_date`), not the delivery or review date. The exception is customer metrics (below). |
| **customer** | A person: `customer_key = md5(customer_unique_id)`, not Olist's per-order `customer_id`. |

## The eight headline metrics

| Metric | Definition | Numerator / denominator | Filters |
|---|---|---|---|
| `gmv` | Gross merchandise value: sum of item prices, **freight excluded** | `sum(price)` over `fct_order_items` | valid orders only |
| `order_count` | Orders placed | `count(*)` over `fct_orders` | **none**: every status, canceled and unavailable included |
| `average_order_value` | GMV per valid order | `gmv` / distinct valid orders that have at least one item | valid orders only |
| `items_per_order` | Order lines per valid order | `count(order lines)` / distinct valid orders that have at least one item | valid orders only |
| `on_time_delivery_rate` | Share of delivered orders that arrived on time (0 to 1) | distinct on-time orders / distinct delivered orders | delivered orders only; undelivered orders are in neither side |
| `average_review_score` | Mean star rating (1 to 5) | `avg(review_score)` over `fct_reviews` | all reviews, one row per (review_id, order_id); every order status |
| `freight_ratio` | Freight as a fraction of merchandise value | `sum(freight_value)` / `gmv` | valid orders only |
| `repeat_customer_rate` | Share of customers with more than one **valid** order (0 to 1) | customers with `valid_order_count > 1` (`is_repeat_customer`) / customers with `valid_order_count >= 1` (`valid_customer_count`) | numerator and denominator share the valid-order definition, so customers whose only orders were canceled/unavailable are in neither; time axis = **first order date** (any status), so a customer is bucketed by their first order even if that one was canceled. `new_customer_count` still counts all customers by first-order date |

Notes that bite:

* `order_count` includes canceled/unavailable orders; `valid_order_count` (extra metric) does not.
  "How many orders did we receive in 2017" is `order_count`; "how many orders generated revenue"
  is `valid_order_count`.
* `gmv` includes orders that are only `created`/`approved`/`invoiced`/`processing`/`shipped`
  (placed, not yet delivered). Filter `order_status = 'delivered'` for realised revenue.
* `average_order_value` and `items_per_order` use *orders with at least one item* as denominator,
  so item-less orders never dilute them. When sliced by `product_category` or `seller_*`, an order
  counts once per category/seller it touches.
* `on_time_delivery_rate` sliced by seller counts an order once per seller on it. Unsliced it equals
  `avg(is_delivered_on_time::int) filter (where is_delivered)` on `fct_orders`.
* `average_review_score` can be sliced by order-level dimensions only (status, customer state/city,
  payment type), not by seller or category (an order can have many of each). Use SQL on marts for
  those.
* `repeat_customer_rate` by month answers "of customers acquired in that month, how many have
  ordered again" (valid orders only). It is not "share of that month's orders that came from repeat customers".
* Sample-data caveat: on the committed synthetic sample the numbers are plausible but not real
  Olist numbers.

## Extra metrics

`valid_order_count`, `payment_value_total` (sum of `fct_payments.payment_value`, any order status;
differs from GMV because it includes freight, vouchers and invalid orders), `new_customer_count`,
`review_count`. Building blocks used inside ratios: `valid_freight`, `valid_order_lines`,
`valid_orders_with_items`, `delivered_orders`, `on_time_orders`, `repeat_customers`, `valid_customer_count`.

## Time grains

All metrics support `metric_time` at `day`, `week` (ISO, Monday start), `month`, `quarter`, `year`.
Request them as `metric_time__day`, `metric_time__week`, ... Time spine: `marts.dim_date`
(whole calendar years covering the data).

## Dimensions

The contract dimension names map to MetricFlow's entity-qualified names. Use these exact strings in
`--group-by` / `where`:

| Contract dimension | MetricFlow name | Available for |
|---|---|---|
| `order_status` | `order__order_status` | all order-based metrics |
| `customer_state` | `order__customer_state` (customer metrics: `customer__customer_state`) | all |
| `customer_city` (extra) | `order__customer_city` (customer metrics: `customer__customer_city`) | all |
| `payment_type` | `order__payment_type` = the order's **primary** payment type (largest amount; ties by sequence). `payment_value_total` also has `payment__payment_type` per individual payment | all order-based metrics |
| `product_category` | `product__product_category` (English; `unknown` = no category). `product__product_category_pt` for Portuguese | `gmv`, `average_order_value`, `items_per_order`, `freight_ratio`, `on_time_delivery_rate` (item-grain metrics) |
| `seller_state` | `seller__seller_state` | item-grain metrics |
| `seller_id` | `seller__seller_id` (also `seller__seller_city`) | item-grain metrics |

| Metric | Cannot be sliced by |
|---|---|
| `order_count`, `valid_order_count` | `product_category`, `seller_*` (fan-out) |
| `average_review_score`, `review_count` | `product_category`, `seller_*` (fan-out) |
| `repeat_customer_rate`, `new_customer_count` | everything except customer state/city and time |

MetricFlow also lists multi-hop duplicates such as `order__customer__customer_state`; prefer the
names in the table above.

## Running MetricFlow locally

```bash
export POSTGRES_PORT=5433            # project default (compose, dbt, settings); override if needed
cd dbt && export DBT_PROFILES_DIR=.
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8   # needed on Windows: the CLI spinner prints emoji
uv run dbt parse --project-dir . --profiles-dir .     # writes target/semantic_manifest.json
uv run mf validate-configs
uv run mf list metrics
uv run mf query --metrics gmv,order_count --group-by order__customer_state,metric_time__month
uv run mf query --metrics gmv --group-by seller__seller_state --explain   # prints the SQL
```

`mf` reads the project in the current directory and takes ~10 s per call (manifest load). The SQL
it generates only touches `marts.*` tables, so it can run through the read-only `analyst_ro` role.
