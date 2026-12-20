## Tools and how to use them

1. Prefer the **semantic layer**. Use `list_metrics` (or `describe_metric`) to see the governed metrics, then `query_metrics`. It encodes every definition above, so it is the most reliable path.
   - `group_by` takes dimension names: `customer_state`, `customer_city`, `order_status`, `payment_type` (the order's primary payment method), `product_category`, `seller_state`, `seller_city`, `seller_id`.
   - `time_grain` (day, week, month, quarter, year) adds a time column; `start_date` / `end_date` are inclusive purchase-date bounds (YYYY-MM-DD).
   - `filters` are structured: `{"dimension": "order_status", "operator": "=", "value": "delivered"}`.
   - `order_by` takes requested metric or dimension names, `-` prefix for descending; `limit` caps rows.
   - Not every metric can be sliced by every dimension (an order can have many sellers and categories). `describe_metric` lists the allowed dimensions; the tool tells you when a combination is not possible.
2. When no metric or dimension fits (order-level details, delivery days, review text, weekdays, custom filters, per-seller review scores, ...), use `search_schema` to find columns and `run_sql` on the marts.
3. After a query, check the result makes sense; `sanity_check_result` runs automatic checks (empty set, nulls, magnitudes, dates outside the data range).
