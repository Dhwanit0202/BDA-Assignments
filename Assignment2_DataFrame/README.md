# Assignment 2: DataFrame Operations and Spark Architecture

**Title:** Sales Data Processing and Business Intelligence Using Spark DataFrames

| File | Purpose |
|---|---|
| `data/sales_data.csv` | Dataset: 1,200 retail transactions, 8 stores, 20 products, 6 categories (Jan–Oct 2026) |
| `generate_sales_data.py` | Script that created the dataset (seed 42, so it is reproducible) |
| `sales_analysis.py` | PySpark implementation of all tasks |
| `output/assignment2_output.txt` | Output of every analytical operation |
| `output/screenshots/` | Spark UI: jobs, SQL queries, query-plan DAG, RDD job DAG |

```bash
pip install pyspark            # Spark 4.x, needs Java 17+
python generate_sales_data.py  # optional: recreates data/sales_data.csv
spark-submit sales_analysis.py # or: python sales_analysis.py --hold 300  (keeps UI at :4040 open)
```

## 1. Dataset
Columns: `TransactionID, ProductName, Category, StoreLocation, QuantitySold, UnitPrice, TransactionDate`.
The data is synthetic, built so that unit prices follow realistic Indian retail ranges. **36 records were deliberately corrupted** so the data-quality step has real problems to find.

## 2–3. DataFrame operations and results

**Schema** (explicit `StructType`, not `inferSchema`):
```
TransactionID string | ProductName string | Category string | StoreLocation string
QuantitySold int     | UnitPrice double   | TransactionDate string (parsed with try_to_date)
```

**Missing / invalid values found**

| Problem | Count | Handling |
|---|---|---|
| Missing ProductName | 6 | dropped (can't attribute revenue) |
| Missing StoreLocation | 6 | kept, labelled `Unknown` |
| Missing QuantitySold | 6 | dropped |
| Negative QuantitySold | 6 | dropped |
| Missing UnitPrice | 6 | dropped |
| Invalid date (`2026-13-45`) | 6 | kept for revenue, date set to null |
| Duplicate IDs | 0 | – |

That leaves **1,176 of 1,200** rows after cleaning.

**Total sales per transaction:** `TotalAmount = QuantitySold × UnitPrice`

**Revenue by category**

| Category | Revenue (₹) | Transactions | Units |
|---|---|---|---|
| Electronics | 1,76,91,395.60 | 367 | 905 |
| Home Appliances | 36,85,581.25 | 188 | 384 |
| Furniture | 23,50,583.49 | 156 | 323 |
| Clothing | 14,97,767.88 | 167 | 748 |
| Footwear | 8,68,075.13 | 113 | 342 |
| Grocery | 6,22,375.58 | 185 | 1,974 |

**Top 5 best-selling products (by units):** Rice 5kg (769), Tea 500g (694), Cooking Oil 1L (511), Jacket (274), T-Shirt (255).
By revenue, the most profitable lines are Laptop (₹66.7 L), LED TV (₹57.1 L) and Smartphone (₹33.8 L). Grocery moves the most units but brings in the least money.

**Location-wise revenue:** Hyderabad ₹38.9 L > Mumbai ₹38.2 L > Faridabad ₹38.0 L > Delhi > Chennai > Kolkata > Pune > Bengaluru ₹26.5 L. Mumbai has the highest average ticket (₹28,113).

**Transactions > ₹10,000:** **581** (largest: T01142, 4 Laptops in Mumbai, ₹2,37,744.88).

## 4. Grouping, aggregation, sorting, filtering
* `groupBy("Category","StoreLocation").agg(sum, max).filter(Revenue > 5,00,000).orderBy(...)` returns 11 category–store pairs. All 8 Electronics stores qualify, plus Home Appliances in Hyderabad, Faridabad and Chennai.
* Monthly revenue trend with `date_format` + `groupBy`.
* The same category query written in **Spark SQL** gives identical results. Both APIs compile to the same plan.

## 5. RDD vs DataFrame

The same "revenue per category" was computed with both APIs. The results matched exactly:

| | RDD (`textFile → map → reduceByKey`) | DataFrame (`read.csv → groupBy → agg`) |
|---|---|---|
| Data representation | Distributed collection of opaque Python objects (tuples). Spark doesn't know their structure | Distributed table with a **schema** (named, typed columns) |
| Parsing / cleaning | Manual: `split(",")`, `try/except`, header removal | Built-in CSV reader, schema enforcement, null handling |
| Optimisation | None. Runs exactly as written | **Catalyst** optimiser + **Tungsten** binary memory format and code generation |
| Execution (PySpark) | Every row is serialised to Python worker processes and back | Runs entirely in the JVM. Python only sends the plan |
| Time in this run | **1.47 s** | **0.31 s** (~4.7× faster) |
| Spark UI | Shows up only in Jobs/Stages (`textFile`, `partitionBy`, `mapPartitions`) | Also gets a **SQL / DataFrame** tab with a full query-plan graph |
| Best for | Unstructured data, low-level control, custom partitioning | Structured / semi-structured data, SQL-style analytics (most work) |

## 6. Spark UI: execution plan and DAG

**Query-plan DAG** (SQL tab, Query 21: the lazy-evaluation query):

![SQL plan](output/screenshots/03_sql_plan_dag_lazy_query.png)

Reading it bottom-up from `Scan csv`:
* **369** Electronics rows come out of the scan, because the `Category` filter was pushed down. Only **247** survive `TotalAmount > 10000`.
* The shaded box **(1)** is a *whole-stage code-generation* stage: Filter, Project and the partial HashAggregate are fused into one generated Java function.
* `Exchange` is the shuffle. Only **9 rows** (one partial sum per store) cross it, thanks to map-side partial aggregation.
* `AQEShuffleRead` is Adaptive Query Execution coalescing the shuffle partitions at runtime. Box **(2)** is the final aggregate, then `TakeOrderedAndProject` handles the `orderBy` + `show()`.

**RDD job DAG** (Job 38, `05_rdd_job_dag_rdd_vs_df.png`): `textFile → … → partitionBy → mapPartitions`. The RDD version has no query plan, only raw stages. Stage 57 is *skipped* because its shuffle output was reused from the `sortBy` sampling job.

Other screenshots: `01_spark_ui_jobs.png` (all jobs), `02_sql_queries.png` (all DataFrame queries), `04_dataframe_plan_rdd_vs_df.png` (DataFrame side of the comparison).

## 7. Lazy evaluation and Catalyst optimisation

**Lazy evaluation:** building 5 transformations (`read.csv → withColumn → filter → select → filter → groupBy.agg`) took **0.03 s** and created **no job**. The query only ran when `show()` was called. That gap is what allows optimisation: Spark sees the whole query before running any of it.

**How Catalyst optimised it** (from `explain("extended")` in the output file):

1. **Parsed → Analyzed plan:** column names resolved against the schema and types checked.
2. **Optimized logical plan:** rule-based rewrites:
   * **Filter combining.** The two `.filter()` calls became one `Filter` node.
   * **Predicate pushdown.** `Category = 'Electronics'` (plus `IsNotNull` checks) moved into the file scan, shown as `PushedFilters`. The `TotalAmount > 10000` filter is on a computed column, so it stays in Spark.
   * **Column pruning.** The scan's `ReadSchema` has 4 of 7 columns. `TransactionID`, `ProductName` and `TransactionDate` are never read.
   * **Projection collapsing.** `withColumn` + `select` became a single `Project`.
3. **Physical plan:** picked `HashAggregate` with **partial aggregation** before the `Exchange`, so less data is shuffled.
4. **Code generation (Tungsten):** fused operators compile to JVM bytecode and work on compact binary rows, not Java objects.
5. **AQE** (`AdaptiveSparkPlan`) re-plans at runtime using real shuffle statistics.
