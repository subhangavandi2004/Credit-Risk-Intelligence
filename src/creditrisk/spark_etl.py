"""PySpark batch version of the feature pipeline, for data too large for Pandas."""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import ROOT
from .data import query


def add_features_spark(df: DataFrame) -> DataFrame:
    r = F.col("interest_rate") / 1200
    emi = F.col("loan_amount") * r / (1 - F.pow(1 + r, -F.col("term_months")))
    return (df.withColumn("emi", emi)
              .withColumn("dti", (F.col("existing_emi") + F.col("emi")) / (F.col("annual_income") / 12))
              .withColumn("loan_to_income", F.col("loan_amount") / F.col("annual_income")))


def main() -> None:
    spark = SparkSession.builder.master("local[*]").appName("creditrisk-etl").getOrCreate()
    try:
        feats = add_features_spark(spark.createDataFrame(query("training_data.sql")))
        feats.write.mode("overwrite").partitionBy("purpose").parquet(str(ROOT / "data" / "features"))
        feats.groupBy("purpose").agg(
            F.count("*").alias("loans"),
            F.round(F.avg("dti"), 3).alias("avg_dti"),
            F.round(F.avg("defaulted"), 3).alias("default_rate"),
        ).orderBy("purpose").show()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
