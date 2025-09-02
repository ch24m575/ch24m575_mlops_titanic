import pyspark
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler, Imputer, StringIndexer
import mlflow
import mlflow.spark
import os
import sys
import yaml
import shutil
import json

# Function to get or create a Spark session
def get_spark_session():
    return SparkSession.builder.appName("TitanicModelTraining").master("local[*]").getOrCreate()

# Load parameters from params.yaml
def load_params(file_path):
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)

def train_model(spark, processed_data_path, params_file):
    params = load_params(params_file)
    model_params = params['train']['random_forest']
    model_name = params['train']['model_name']

    with mlflow.start_run(run_name="RandomForest_Titanic_Tuning"):
        # Load preprocessed data (this data still has raw columns)
        df = spark.read.parquet(processed_data_path)

        # Split data into training and test sets
        train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

        # Log parameters to MLflow
        mlflow.log_params(model_params)
        mlflow.log_param("data_split_seed", 42)

        # VectorAssembler to create the final 'features' vector
        feature_assembler = VectorAssembler(inputCols=["Pclass", "SibSp", "Parch", "Age_imputed", "Fare_imputed", "Sex_indexed"], outputCol="features")

        # Define the model
        classifier = RandomForestClassifier(labelCol="Survived", featuresCol="features",
                                            numTrees=model_params['num_trees'],
                                            maxDepth=model_params['max_depth'])
        
        # Combine all stages into a single pipeline
        pipeline = Pipeline(stages=[
            feature_assembler,
            classifier
        ])

        # Train the model with the entire pipeline
        pipeline_model = pipeline.fit(train_df)

        # Make predictions on the test data and evaluate
        predictions = pipeline_model.transform(test_df)
        evaluator = BinaryClassificationEvaluator(labelCol="Survived", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
        auc = evaluator.evaluate(predictions)
        
        # Log metrics to MLflow
        mlflow.log_metric("auc", auc)
        print(f"Model AUC: {auc}")
        
        # Save metrics to a file for DVC to track
        metrics = {"auc": auc}
        os.makedirs("artifacts", exist_ok=True)
        with open("artifacts/metrics.json", "w") as f:
            json.dump(metrics, f)
        
        # Save the model to a local path and log it as an artifact
        local_model_path = os.path.join("artifacts", "spark_model_pipeline")
        if os.path.exists(local_model_path):
            shutil.rmtree(local_model_path)
        pipeline_model.write().overwrite().save(local_model_path)

        mlflow.log_artifacts(local_model_path, "spark-model")
        
        # Register the model in the MLflow Model Registry
        run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/spark-model"
        mlflow.register_model(model_uri=model_uri, name=model_name)
        
        print("Model successfully trained, logged, and registered with MLflow.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python train_tuned.py <processed_data_path> <params_file>", file=sys.stderr)
        sys.exit(-1)
    
    processed_file = sys.argv[1]
    params_path = sys.argv[2]
    
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("Titanic_MLOps_Project")

    spark = get_spark_session()
    train_model(spark, processed_file, params_path)
    spark.stop()
