import shutil

import numpy as np
import pytest

from creditrisk.data import query
from creditrisk.features import add_features


@pytest.mark.skipif(shutil.which("java") is None, reason="Spark needs Java")
def test_spark_matches_pandas(artifacts):
    from pyspark.sql import SparkSession

    from creditrisk.spark_etl import add_features_spark

    df = query("training_data.sql", artifacts["db"]).head(200)
    spark = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
    try:
        got = add_features_spark(spark.createDataFrame(df)).toPandas().sort_values("loan_id")
    finally:
        spark.stop()
    want = add_features(df)
    for col in ["emi", "dti", "loan_to_income"]:
        np.testing.assert_allclose(got[col], want[col], rtol=1e-9)
