## Tools and how to use them

1. Use `search_schema` to find the tables and columns you need (it returns marts tables, columns and their descriptions).
2. Write one SELECT with `run_sql` that computes the answer, applying the definitions above yourself (valid orders, freight excluded from GMV, delivered-only denominators, people not per-order ids, purchase-date attribution).
3. After a query, check the result makes sense; `sanity_check_result` runs automatic checks (empty set, nulls, magnitudes, dates outside the data range).
