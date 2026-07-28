"""
FoodPulse — Apache Spark Data Pipeline
=======================================
Runs on AWS EMR (or EMR Serverless / Glue).
Reads raw order JSON from S3, performs feature engineering,
aggregates for ML training, and writes processed data back to S3.

Trigger: EventBridge schedule (every 2 hours) OR S3 event on new files.

Pipeline Stages:
  1. Raw Ingestion    → S3 raw zone
  2. Cleaning         → Null handling, deduplication, type casting
  3. Feature Eng.     → Time features, rolling aggregates, item embeddings
  4. Aggregation      → Hourly/daily summaries for ML training
  5. ML Features      → Feature vectors for SageMaker
  6. Sentiment Join   → Join with review sentiment scores
  7. Output           → Processed zone (Parquet) + Feature store (JSON)
"""

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    IntegerType, ArrayType, TimestampType, BooleanType
)
import sys
import json
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================
#  CONFIGURATION
# =============================================================
class Config:
    S3_BUCKET = "foodpulse-data-lake"
    RAW_PATH = f"s3://{S3_BUCKET}/raw/orders/"
    PROCESSED_PATH = f"s3://{S3_BUCKET}/processed/orders/"
    FEATURES_PATH = f"s3://{S3_BUCKET}/processed/features/"
    AGGREGATES_PATH = f"s3://{S3_BUCKET}/processed/aggregates/"
    SENTIMENT_PATH = f"s3://{S3_BUCKET}/processed/sentiment/"
    ML_FEATURES_PATH = f"s3://{S3_BUCKET}/ml/features/"
    
    # Feature engineering parameters
    ROLLING_WINDOWS = [7, 14, 30]       # days
    LAG_FEATURES = [1, 2, 3, 7, 14]    # days back
    FORECAST_HORIZON = 48               # hours ahead


# =============================================================
#  SCHEMAS
# =============================================================
ORDER_SCHEMA = StructType([
    StructField("order_id", StringType(), False),
    StructField("restaurant_id", StringType(), False),
    StructField("customer_id", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("items", ArrayType(StructType([
        StructField("item_id", StringType()),
        StructField("item_name", StringType()),
        StructField("category", StringType()),
        StructField("quantity", IntegerType()),
        StructField("price", DoubleType()),
    ])), True),
    StructField("total", DoubleType(), True),
    StructField("channel", StringType(), True),     # delivery | dine-in | takeaway
    StructField("date", StringType(), True),
    StructField("hour", IntegerType(), True),
    StructField("day_of_week", StringType(), True),
    StructField("status", StringType(), True),
])


# =============================================================
#  SPARK SESSION
# =============================================================
def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("FoodPulse-DataPipeline")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        .getOrCreate()
    )


# =============================================================
#  STAGE 1: RAW INGESTION
# =============================================================
def read_raw_orders(spark: SparkSession, date_range_days: int = 7):
    """Read raw JSON orders from S3 for the last N days."""
    logger.info(f"Reading raw orders for last {date_range_days} days")
    
    paths = []
    for i in range(date_range_days):
        d = datetime.utcnow() - timedelta(days=i)
        paths.append(
            f"{Config.RAW_PATH}year={d.year}/month={d.month:02d}/day={d.day:02d}/"
        )
    
    df = (
        spark.read
        .schema(ORDER_SCHEMA)
        .option("recursiveFileLookup", "true")
        .option("mergeSchema", "true")
        .json(paths)
    )
    
    logger.info(f"Raw orders loaded: {df.count():,} records")
    return df


# =============================================================
#  STAGE 2: CLEANING & DEDUPLICATION
# =============================================================
def clean_orders(df):
    """Clean, deduplicate, and cast types."""
    logger.info("Cleaning orders...")
    
    cleaned = (
        df
        # Deduplicate by order_id
        .dropDuplicates(["order_id"])
        
        # Cast timestamp
        .withColumn("ts", F.to_timestamp("timestamp"))
        
        # Extract time features
        .withColumn("order_hour", F.hour("ts"))
        .withColumn("order_date", F.to_date("ts"))
        .withColumn("order_dow", F.dayofweek("ts"))       # 1=Sun, 7=Sat
        .withColumn("order_month", F.month("ts"))
        .withColumn("order_week", F.weekofyear("ts"))
        .withColumn("is_weekend", (F.dayofweek("ts").isin([1, 7])).cast("integer"))
        .withColumn("is_lunch", ((F.hour("ts") >= 12) & (F.hour("ts") <= 14)).cast("integer"))
        .withColumn("is_dinner", ((F.hour("ts") >= 19) & (F.hour("ts") <= 22)).cast("integer"))
        
        # Filter nulls
        .filter(F.col("order_id").isNotNull())
        .filter(F.col("total") > 0)
        .filter(F.col("restaurant_id").isNotNull())
        
        # Cap outliers (orders above 99th percentile revenue)
        .filter(F.col("total") < 10000)
        
        # Normalize channel
        .withColumn("channel", F.lower(F.trim(F.col("channel"))))
    )
    
    logger.info(f"After cleaning: {cleaned.count():,} records")
    return cleaned


# =============================================================
#  STAGE 3: ITEM-LEVEL EXPLOSION
# =============================================================
def explode_items(df):
    """Explode order items array into individual rows for item-level analysis."""
    logger.info("Exploding order items...")
    
    return (
        df
        .withColumn("item", F.explode("items"))
        .select(
            "order_id", "restaurant_id", "customer_id",
            "order_date", "order_hour", "order_dow", "order_month",
            "is_weekend", "is_lunch", "is_dinner", "channel", "total",
            F.col("item.item_id").alias("item_id"),
            F.col("item.item_name").alias("item_name"),
            F.col("item.category").alias("category"),
            F.col("item.quantity").alias("quantity"),
            F.col("item.price").alias("unit_price"),
            (F.col("item.quantity") * F.col("item.price")).alias("item_revenue")
        )
    )


# =============================================================
#  STAGE 4: FEATURE ENGINEERING
# =============================================================
def engineer_features(spark: SparkSession, cleaned_df, item_df):
    """
    Create ML features:
    - Rolling averages (7/14/30 day)
    - Lag features
    - Time-of-day encoding
    - Category demand shares
    - Customer frequency features
    """
    logger.info("Engineering features...")
    
    # Daily aggregates per restaurant
    daily_agg = (
        cleaned_df.groupBy("restaurant_id", "order_date")
        .agg(
            F.count("order_id").alias("daily_orders"),
            F.sum("total").alias("daily_revenue"),
            F.avg("total").alias("avg_order_value"),
            F.countDistinct("customer_id").alias("unique_customers"),
            F.sum("is_weekend").alias("is_weekend"),
        )
        .orderBy("restaurant_id", "order_date")
    )
    
    # Rolling window features
    window_specs = {}
    for w in Config.ROLLING_WINDOWS:
        window_specs[f"roll_{w}d"] = (
            Window.partitionBy("restaurant_id")
            .orderBy(F.col("order_date").cast("timestamp").cast("long"))
            .rangeBetween(-w * 86400, -1)
        )
    
    featured = daily_agg
    for name, ws in window_specs.items():
        featured = (
            featured
            .withColumn(f"orders_{name}_avg", F.avg("daily_orders").over(ws))
            .withColumn(f"revenue_{name}_avg", F.avg("daily_revenue").over(ws))
            .withColumn(f"orders_{name}_std", F.stddev("daily_orders").over(ws))
        )
    
    # Lag features
    lag_window = Window.partitionBy("restaurant_id").orderBy("order_date")
    for lag in Config.LAG_FEATURES:
        featured = featured.withColumn(f"orders_lag_{lag}d", F.lag("daily_orders", lag).over(lag_window))
        featured = featured.withColumn(f"revenue_lag_{lag}d", F.lag("daily_revenue", lag).over(lag_window))
    
    # Hourly distribution features
    hourly_agg = (
        cleaned_df.groupBy("restaurant_id", "order_date", "order_hour")
        .agg(F.count("order_id").alias("hourly_orders"))
    )
    
    peak_hour = (
        hourly_agg.groupBy("restaurant_id", "order_date")
        .agg(F.max(F.struct("hourly_orders", "order_hour")).alias("peak"))
        .withColumn("peak_hour", F.col("peak.order_hour"))
        .withColumn("peak_orders", F.col("peak.hourly_orders"))
        .drop("peak")
    )
    
    featured = featured.join(peak_hour, ["restaurant_id", "order_date"], "left")
    
    # Category demand share
    category_agg = (
        item_df.groupBy("restaurant_id", "order_date", "category")
        .agg(F.sum("quantity").alias("cat_qty"))
    )
    
    total_qty = (
        item_df.groupBy("restaurant_id", "order_date")
        .agg(F.sum("quantity").alias("total_qty"))
    )
    
    cat_share = (
        category_agg.join(total_qty, ["restaurant_id", "order_date"])
        .withColumn("cat_share", F.col("cat_qty") / F.col("total_qty"))
        .groupBy("restaurant_id", "order_date")
        .pivot("category", ["Main Course", "Rice", "Starter", "Fast Food", "Dessert", "Beverages"])
        .agg(F.first("cat_share"))
    )
    
    featured = featured.join(cat_share, ["restaurant_id", "order_date"], "left")
    
    logger.info(f"Feature matrix shape: {featured.count()} rows × {len(featured.columns)} cols")
    return featured


# =============================================================
#  STAGE 5: SENTIMENT INTEGRATION
# =============================================================
def load_and_join_sentiment(spark: SparkSession, features_df):
    """
    Join customer sentiment scores from review pipeline.
    Sentiment data is written by a separate NLP Lambda processing Zomato/Swiggy reviews.
    """
    logger.info("Joining sentiment scores...")
    
    try:
        sentiment_df = (
            spark.read.parquet(Config.SENTIMENT_PATH)
            .select("restaurant_id", "review_date", "avg_sentiment", "review_count",
                    "positive_pct", "negative_pct")
            .withColumnRenamed("review_date", "order_date")
        )
        
        joined = features_df.join(sentiment_df, ["restaurant_id", "order_date"], "left")
        
        # Fill missing sentiment with neutral baseline
        joined = (
            joined
            .fillna({"avg_sentiment": 0.65, "review_count": 0, "positive_pct": 0.65, "negative_pct": 0.15})
        )
        
        logger.info("Sentiment joined successfully")
        return joined
    
    except Exception as e:
        logger.warning(f"Sentiment data unavailable: {e}. Proceeding without sentiment features.")
        return (
            features_df
            .withColumn("avg_sentiment", F.lit(0.65))
            .withColumn("review_count", F.lit(0))
            .withColumn("positive_pct", F.lit(0.65))
            .withColumn("negative_pct", F.lit(0.15))
        )


# =============================================================
#  STAGE 6: ML FEATURE VECTOR PREPARATION
# =============================================================
def prepare_ml_features(features_df, restaurant_id: str):
    """
    Prepare final feature vector for SageMaker training/inference.
    Outputs per-restaurant JSON with the latest feature snapshot.
    """
    logger.info(f"Preparing ML features for {restaurant_id}")
    
    latest = (
        features_df
        .filter(F.col("restaurant_id") == restaurant_id)
        .orderBy(F.col("order_date").desc())
        .limit(1)
    )
    
    if latest.count() == 0:
        return None
    
    row = latest.first()
    
    return {
        "restaurant_id": restaurant_id,
        "feature_date": str(row["order_date"]),
        "generated_at": datetime.utcnow().isoformat(),
        "features": {
            "last_7_days_avg": float(row.get("orders_roll_7d_avg") or 0),
            "last_14_days_avg": float(row.get("orders_roll_14d_avg") or 0),
            "last_30_days_avg": float(row.get("orders_roll_30d_avg") or 0),
            "lag_1d": float(row.get("orders_lag_1d") or 0),
            "lag_7d": float(row.get("orders_lag_7d") or 0),
            "lag_14d": float(row.get("orders_lag_14d") or 0),
            "avg_order_value": float(row.get("avg_order_value") or 0),
            "unique_customers": int(row.get("unique_customers") or 0),
            "peak_hour": int(row.get("peak_hour") or 19),
            "sentiment_score": float(row.get("avg_sentiment") or 0.65),
            "positive_review_pct": float(row.get("positive_pct") or 0.65),
            "is_weekend": int(row.get("is_weekend") or 0),
            "main_course_share": float(row.get("Main Course") or 0.35),
            "rice_share": float(row.get("Rice") or 0.22),
            "starter_share": float(row.get("Starter") or 0.18),
        },
        "target": float(row.get("daily_orders") or 0)
    }


# =============================================================
#  STAGE 7: AGGREGATED REPORTS
# =============================================================
def generate_reports(spark: SparkSession, cleaned_df, item_df, date: str):
    """Generate daily/weekly aggregated reports and write to S3."""
    logger.info(f"Generating reports for {date}")
    
    # --- Daily Summary ---
    daily_summary = (
        cleaned_df.filter(F.col("order_date") == date)
        .groupBy("restaurant_id", "channel")
        .agg(
            F.count("order_id").alias("orders"),
            F.sum("total").alias("revenue"),
            F.avg("total").alias("avg_order_value"),
            F.countDistinct("customer_id").alias("unique_customers")
        )
    )
    
    # --- Item Performance ---
    item_summary = (
        item_df.filter(F.col("order_date") == date)
        .groupBy("restaurant_id", "item_name", "category")
        .agg(
            F.sum("quantity").alias("total_qty_sold"),
            F.sum("item_revenue").alias("total_revenue"),
            F.count("order_id").alias("order_count")
        )
        .withColumn("revenue_rank", F.dense_rank().over(
            Window.partitionBy("restaurant_id").orderBy(F.col("total_revenue").desc())
        ))
    )
    
    # --- Hourly Pattern ---
    hourly_pattern = (
        cleaned_df.filter(F.col("order_date") == date)
        .groupBy("restaurant_id", "order_hour")
        .agg(F.count("order_id").alias("orders"), F.sum("total").alias("revenue"))
        .orderBy("restaurant_id", "order_hour")
    )
    
    # Write all to S3 as Parquet
    year, month, day = date[:4], date[5:7], date[8:10]
    base = f"{Config.AGGREGATES_PATH}year={year}/month={month}/day={day}/"
    
    daily_summary.write.mode("overwrite").parquet(f"{base}daily_summary/")
    item_summary.write.mode("overwrite").parquet(f"{base}item_summary/")
    hourly_pattern.write.mode("overwrite").parquet(f"{base}hourly_pattern/")
    
    logger.info(f"Reports written to {base}")


# =============================================================
#  MAIN PIPELINE ORCHESTRATOR
# =============================================================
def run_pipeline(
    spark: SparkSession,
    date: str = None,
    mode: str = "incremental",           # incremental | full
    restaurant_ids: list = None
):
    """
    Main pipeline orchestrator.
    
    Args:
        date: Target date (YYYY-MM-DD), defaults to today
        mode: 'incremental' (last 7 days) or 'full' (all historical)
        restaurant_ids: List of restaurant IDs to process, or None for all
    """
    if date is None:
        date = datetime.utcnow().strftime('%Y-%m-%d')
    
    logger.info(f"=== FoodPulse Pipeline START === mode={mode} date={date} ===")
    start_time = datetime.utcnow()
    
    # ---- Stage 1: Read Raw ----
    days = 7 if mode == "incremental" else 365
    raw_df = read_raw_orders(spark, date_range_days=days)
    
    # ---- Stage 2: Clean ----
    cleaned_df = clean_orders(raw_df)
    
    # Cache for multiple stages
    cleaned_df.cache()
    
    # ---- Stage 3: Explode Items ----
    item_df = explode_items(cleaned_df)
    item_df.cache()
    
    # ---- Stage 4: Feature Engineering ----
    features_df = engineer_features(spark, cleaned_df, item_df)
    
    # ---- Stage 5: Sentiment Join ----
    enriched_df = load_and_join_sentiment(spark, features_df)
    
    # ---- Stage 6: Write Processed Data (Parquet, partitioned) ----
    (
        cleaned_df.write
        .mode("overwrite" if mode == "full" else "append")
        .partitionBy("restaurant_id", "order_date")
        .parquet(Config.PROCESSED_PATH)
    )
    
    # ---- Stage 7: Write Features for ML ----
    (
        enriched_df.write
        .mode("overwrite")
        .partitionBy("restaurant_id")
        .parquet(Config.ML_FEATURES_PATH)
    )
    
    # ---- Stage 8: Generate per-restaurant feature JSON for Lambda ----
    if restaurant_ids is None:
        restaurant_ids = [row["restaurant_id"] for row in cleaned_df.select("restaurant_id").distinct().collect()]
    
    for rid in restaurant_ids:
        ml_features = prepare_ml_features(enriched_df, rid)
        if ml_features:
            from boto3 import client as boto3_client
            s3_client = boto3_client('s3')
            s3_client.put_object(
                Bucket=Config.S3_BUCKET,
                Key=f"processed/features/{rid}/latest.json",
                Body=json.dumps(ml_features),
                ContentType='application/json'
            )
            logger.info(f"ML features written for {rid}")
    
    # ---- Stage 9: Reports ----
    generate_reports(spark, cleaned_df, item_df, date)
    
    # ---- Done ----
    duration = (datetime.utcnow() - start_time).total_seconds()
    logger.info(f"=== Pipeline COMPLETE in {duration:.1f}s ===")
    
    cleaned_df.unpersist()
    item_df.unpersist()
    
    return {
        "status": "success",
        "date": date,
        "mode": mode,
        "duration_seconds": duration,
        "restaurants_processed": len(restaurant_ids)
    }


# =============================================================
#  ENTRY POINT (EMR job submission)
# =============================================================
if __name__ == "__main__":
    args = sys.argv[1:]
    params = {}
    for arg in args:
        if '=' in arg:
            k, v = arg.split('=', 1)
            params[k.lstrip('--')] = v
    
    spark = create_spark_session()
    
    result = run_pipeline(
        spark=spark,
        date=params.get('date'),
        mode=params.get('mode', 'incremental'),
        restaurant_ids=params.get('restaurant_ids', '').split(',') if params.get('restaurant_ids') else None
    )
    
    print(json.dumps(result, indent=2))
    spark.stop()