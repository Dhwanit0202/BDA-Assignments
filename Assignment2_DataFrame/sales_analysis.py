"""
ASSIGNMENT 2: DataFrame Operations and Spark Architecture
Title : Sales Data Processing and Business Intelligence Using Spark DataFrames

Run   : spark-submit sales_analysis.py          (or: python sales_analysis.py)
Hold the Spark UI open for screenshots:  python sales_analysis.py --hold 300
Spark UI: http://localhost:4040
"""
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType,
                               IntegerType, DoubleType)

DATA = "data/sales_data.csv"


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


spark = (SparkSession.builder
         .appName("Assignment2-SalesAnalysis-DataFrame")
         .master("local[4]")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

# ---------------------------------------------------------------------------
# Task 2: Create a DataFrame by loading the CSV (explicit schema)
# ---------------------------------------------------------------------------
schema = StructType([
    StructField("TransactionID",   StringType(),  True),
    StructField("ProductName",     StringType(),  True),
    StructField("Category",        StringType(),  True),
    StructField("StoreLocation",   StringType(),  True),
    StructField("QuantitySold",    IntegerType(), True),
    StructField("UnitPrice",       DoubleType(),  True),
    StructField("TransactionDate", StringType(),  True),   # parsed + validated below
])
raw_df = spark.read.csv(DATA, header=True, schema=schema)

# ---------------------------------------------------------------------------
# Task 3a: Schema and structure
# ---------------------------------------------------------------------------
section("TASK 3a: SCHEMA AND STRUCTURE")
raw_df.printSchema()
print(f"Rows: {raw_df.count()}   Columns: {len(raw_df.columns)}")
print(f"Partitions: {raw_df.rdd.getNumPartitions()}")
raw_df.show(10, truncate=False)
print("Summary statistics:")
raw_df.describe("QuantitySold", "UnitPrice").show()

# ---------------------------------------------------------------------------
# Task 3b: Identify missing or invalid values
# ---------------------------------------------------------------------------
section("TASK 3b: MISSING / INVALID VALUES")
df = raw_df.withColumn("TxnDate", F.try_to_date(F.col("TransactionDate"), "yyyy-MM-dd"))

missing = df.select([
    F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == ""), 1).otherwise(0)).alias(c)
    for c in raw_df.columns
])
print("Null / empty count per column:")
missing.show(truncate=False)

invalid = df.select(
    F.sum(F.when(F.col("QuantitySold") <= 0, 1).otherwise(0)).alias("NonPositiveQuantity"),
    F.sum(F.when(F.col("UnitPrice") <= 0, 1).otherwise(0)).alias("NonPositivePrice"),
    F.sum(F.when(F.col("TransactionDate").isNotNull() & F.col("TxnDate").isNull(), 1)
          .otherwise(0)).alias("InvalidDate"),
    (F.count("*") - F.countDistinct("TransactionID")).alias("DuplicateIDs"),
)
print("Invalid values:")
invalid.show(truncate=False)

bad_rows = df.filter(
    F.col("ProductName").isNull() | F.col("StoreLocation").isNull() |
    F.col("QuantitySold").isNull() | (F.col("QuantitySold") <= 0) |
    F.col("UnitPrice").isNull() | F.col("TxnDate").isNull())
print(f"Rows with at least one problem: {bad_rows.count()}  (sample below)")
bad_rows.drop("TxnDate").show(12, truncate=False)

# Cleaning strategy:
#   * quantity / price / product missing or invalid -> row cannot be valued -> drop
#   * store location missing                         -> keep, label 'Unknown'
#   * invalid date                                   -> keep for revenue, date stays null
clean_df = (df
            .filter(F.col("ProductName").isNotNull())
            .filter(F.col("QuantitySold").isNotNull() & (F.col("QuantitySold") > 0))
            .filter(F.col("UnitPrice").isNotNull() & (F.col("UnitPrice") > 0))
            .fillna({"StoreLocation": "Unknown"})
            .drop("TransactionDate")
            .withColumnRenamed("TxnDate", "TransactionDate"))
print(f"Clean rows kept: {clean_df.count()} of {raw_df.count()}")

# ---------------------------------------------------------------------------
# Task 3c: Total sales amount per transaction
# ---------------------------------------------------------------------------
section("TASK 3c: TOTAL SALES AMOUNT PER TRANSACTION")
sales_df = clean_df.withColumn("TotalAmount",
                               F.round(F.col("QuantitySold") * F.col("UnitPrice"), 2))
sales_df.cache()
sales_df.select("TransactionID", "ProductName", "QuantitySold", "UnitPrice",
                "TotalAmount").show(10, truncate=False)

# ---------------------------------------------------------------------------
# Task 3d: Revenue by product category
# ---------------------------------------------------------------------------
section("TASK 3d: TOTAL REVENUE BY CATEGORY")
cat_rev = (sales_df.groupBy("Category")
           .agg(F.sum("TotalAmount").cast("decimal(18,2)").alias("TotalRevenue"),
                F.count("*").alias("Transactions"),
                F.sum("QuantitySold").alias("UnitsSold"))
           .orderBy(F.desc("TotalRevenue")))
cat_rev.show(truncate=False)

# ---------------------------------------------------------------------------
# Task 3e: Top five best-selling products (by units sold)
# ---------------------------------------------------------------------------
section("TASK 3e: TOP 5 BEST-SELLING PRODUCTS (by quantity)")
top5 = (sales_df.groupBy("ProductName", "Category")
        .agg(F.sum("QuantitySold").alias("UnitsSold"),
             F.sum("TotalAmount").cast("decimal(18,2)").alias("Revenue"))
        .orderBy(F.desc("UnitsSold"))
        .limit(5))
top5.show(truncate=False)
print("Top 5 products by revenue (most profitable lines):")
(sales_df.groupBy("ProductName")
 .agg(F.sum("TotalAmount").cast("decimal(18,2)").alias("Revenue"))
 .orderBy(F.desc("Revenue")).limit(5).show(truncate=False))

# ---------------------------------------------------------------------------
# Task 3f: Location-wise revenue
# ---------------------------------------------------------------------------
section("TASK 3f: LOCATION-WISE REVENUE")
loc_rev = (sales_df.groupBy("StoreLocation")
           .agg(F.sum("TotalAmount").cast("decimal(18,2)").alias("TotalRevenue"),
                F.count("*").alias("Transactions"),
                F.round(F.avg("TotalAmount"), 2).alias("AvgTicket"))
           .orderBy(F.desc("TotalRevenue")))
loc_rev.show(truncate=False)

# ---------------------------------------------------------------------------
# Task 3g: Transactions with total amount > Rs 10,000
# ---------------------------------------------------------------------------
section("TASK 3g: TRANSACTIONS WITH TOTAL AMOUNT > Rs 10,000")
big = sales_df.filter(F.col("TotalAmount") > 10000).orderBy(F.desc("TotalAmount"))
print(f"Count: {big.count()} transactions")
big.select("TransactionID", "ProductName", "StoreLocation", "QuantitySold",
           "UnitPrice", "TotalAmount").show(10, truncate=False)

# ---------------------------------------------------------------------------
# Task 4: Grouping, aggregation, sorting and filtering (combined)
# ---------------------------------------------------------------------------
section("TASK 4: GROUP + AGG + SORT + FILTER (category x location, revenue > Rs 5 lakh)")
combo = (sales_df.groupBy("Category", "StoreLocation")
         .agg(F.sum("TotalAmount").cast("decimal(18,2)").alias("Revenue"),
              F.max("TotalAmount").alias("LargestSale"))
         .filter(F.col("Revenue") > 500000)
         .orderBy("Category", F.desc("Revenue")))
combo.show(50, truncate=False)

print("Monthly revenue trend:")
(sales_df.filter(F.col("TransactionDate").isNotNull())
 .groupBy(F.date_format("TransactionDate", "yyyy-MM").alias("Month"))
 .agg(F.sum("TotalAmount").cast("decimal(18,2)").alias("Revenue"))
 .orderBy("Month").show(12, truncate=False))

print("Same question in Spark SQL (category revenue):")
sales_df.createOrReplaceTempView("sales")
spark.sql("""
    SELECT Category, CAST(SUM(TotalAmount) AS DECIMAL(18,2)) AS Revenue
    FROM sales GROUP BY Category ORDER BY Revenue DESC
""").show(truncate=False)

# ---------------------------------------------------------------------------
# Task 5: RDD vs DataFrame — same computation, both APIs
# ---------------------------------------------------------------------------
section("TASK 5: RDD vs DATAFRAME (revenue per category)")


def parse(line):
    p = line.split(",")
    try:
        q, price = int(p[4]), float(p[5])
    except ValueError:
        return None
    if not p[1] or q <= 0 or price <= 0:
        return None
    return (p[2], q * price)


t0 = time.time()
lines = spark.sparkContext.textFile(DATA)
header = lines.first()
rdd_result = (lines.filter(lambda l: l != header)
              .map(parse).filter(lambda x: x is not None)
              .reduceByKey(lambda a, b: a + b)
              .sortBy(lambda kv: -kv[1])
              .collect())
rdd_time = time.time() - t0

t0 = time.time()
df_result = (spark.read.csv(DATA, header=True, schema=schema)
             .filter("ProductName IS NOT NULL AND QuantitySold > 0 AND UnitPrice > 0")
             .groupBy("Category")
             .agg(F.sum(F.col("QuantitySold") * F.col("UnitPrice")).alias("rev"))
             .orderBy(F.desc("rev"))
             .collect())
df_time = time.time() - t0

print(f"{'Category':<18}{'RDD revenue':>16}{'DataFrame revenue':>20}")
for (c, r), row in zip(rdd_result, df_result):
    print(f"{c:<18}{r:>16,.2f}{row['rev']:>20,.2f}")
print(f"\nRDD API time      : {rdd_time:.3f} s  (Python lambdas, rows pickled to Python workers)")
print(f"DataFrame API time: {df_time:.3f} s  (Catalyst-optimised, runs in the JVM / Tungsten)")
print("Results match:", all(abs(r - row['rev']) < 0.01 and c == row['Category']
                            for (c, r), row in zip(rdd_result, df_result)))

# ---------------------------------------------------------------------------
# Task 6 & 7: Execution plan, lazy evaluation, Catalyst optimisation
# ---------------------------------------------------------------------------
section("TASK 7: LAZY EVALUATION")
t0 = time.time()
lazy_q = (spark.read.csv(DATA, header=True, schema=schema)
          .withColumn("TotalAmount", F.col("QuantitySold") * F.col("UnitPrice"))
          .filter(F.col("Category") == "Electronics")
          .select("StoreLocation", "TotalAmount")
          .filter(F.col("TotalAmount") > 10000)
          .groupBy("StoreLocation").agg(F.sum("TotalAmount").cast("decimal(18,2)").alias("Revenue")))
print(f"Building 5 transformations took {time.time() - t0:.4f} s -> no Spark job yet "
      f"(check the Jobs tab: nothing new appears)")
t0 = time.time()
lazy_q.orderBy(F.desc("Revenue")).show()
print(f"show() (an action) took {time.time() - t0:.3f} s -> a job was triggered now")

section("TASK 6/7: EXECUTION PLAN (explain extended) - Catalyst optimisation")
lazy_q.explain(mode="extended")
print("""
What Catalyst did (compare 'Analyzed' vs 'Optimized' plans above):
  * Filter combining   : the two separate .filter() calls became ONE Filter node.
  * Predicate pushdown : Category = 'Electronics' (plus IsNotNull checks) is pushed into the
                         FileScan (PushedFilters), so rows are discarded while reading.
                         TotalAmount > 10000 is on a computed column, so it stays in Spark.
  * Column pruning     : the FileScan ReadSchema has only 4 of the 7 columns;
                         TransactionID, ProductName and TransactionDate are never read.
  * Projection collapse: the withColumn + select pair became a single Project.
  * Two-phase aggregate: partial_sum before the Exchange (shuffle), final sum after it,
                         so far less data crosses the network.
  * AdaptiveSparkPlan  : AQE can re-optimise at runtime (e.g. coalesce shuffle partitions).
""")
print("Formatted physical plan:")
lazy_q.explain(mode="formatted")

if "--hold" in sys.argv:
    secs = int(sys.argv[sys.argv.index("--hold") + 1])
    print(f"Holding Spark UI at {spark.sparkContext.uiWebUrl} for {secs}s ...")
    time.sleep(secs)

spark.stop()
