# bdm-a2-template

This template will help you load the wind data from a database and help setup machine learning code that tracks experiments and runs using MLFlow.  
``Assignment_2-Template_MLFlow_Project.py``: Script useful if you make a MLFlow Project, such that your code is scientifically reproducable  
``Assignment_2-Template.ipynb``: Notebook useful if you are uncomfortable with scripts and want detailed explanations of code.   

Steps for ``Assignment_2-Template_MLFlow_Project.py``:

1. Imports and MLflow Setup
Libraries Imported:
Data manipulation: pandas, numpy
Machine learning: scikit-learn (including pipelines, models, and evaluation metrics)
Database connection: InfluxDBClient
Model tracking and deployment: mlflow, MlflowClient
Visualization (commented out/not used): matplotlib, seaborn
MLflow Tracking URI:
Sets the MLflow tracking URI to http://127.0.0.1:5001 for logging experiments and models.

2. Data Retrieval from InfluxDB
Database Connection:
Connects to the InfluxDB database orkney using provided credentials.
Data Queries:
Power Generation Data:
Retrieves the last days (default 180) of power generation data from the Generation measurement.
Weather Forecast Data:
Retrieves the last days of weather forecast data from the MetForecasts measurement with a lead time of 1 hour.
Data Transformation:
Converts the retrieved InfluxDB result sets into pandas DataFrames using the set_to_dataframe function.

3. Data Preprocessing
Custom Transformer Class: CombinedDataPreprocessor
Purpose: Preprocesses wind data for modeling.

Key Operations:
Resampling: Resamples numeric (Speed) and categorical (Direction) data to hourly intervals.
Encoding Wind Direction:
Maps wind direction categories to degrees.
Converts degrees to radians.
Creates sine and cosine features to represent wind direction cyclically.

Outlier Removal:
Removes outliers in Speed using the Interquartile Range (IQR) method.

Feature Selection:
Returns a DataFrame with Speed, Direction_sin, and Direction_cos.

Data Processing:
Applies the CombinedDataPreprocessor to the wind forecast DataFrame.
Resamples and sums the power generation data to hourly totals.

Data Alignment:
Identifies common timestamps between the processed wind data and power data.
Aligns and combines the features and target variable into a single DataFrame.
Drops any rows with missing values.

4. Model Preparation
Feature and Target Variables:
Features (X): Speed, Direction_sin, Direction_cos.
Target (y): Total power generation.

Data Splitting:
Uses TimeSeriesSplit with 5 splits to partition the data, maintaining the time order.
The last fold is used as the test set.

Model Definitions and Hyperparameters:
Linear Regression: LinearRegression without hyperparameters.
Decision Tree Regressor: DecisionTreeRegressor with a grid of hyperparameters (max depth, min samples split, min samples leaf).
Random Forest Regressor: RandomForestRegressor with a grid of hyperparameters (max depth, number of estimators, min samples split).

5. Model Training and Selection
Model Experimentation Function: model_experimentation

Purpose: Trains and evaluates models using cross-validation and hyperparameter tuning.

Process:
Iterates over each model and its parameter grid.
Sets up an MLflow experiment for each model.
Uses GridSearchCV with TimeSeriesSplit to find the best hyperparameters based on negative Mean Absolute Error (MAE).
Logs parameters, metrics, and models to MLflow.
Keeps track of the best overall model across all models tested.

Model Registration:
Registers the best overall model in MLflow Model Registry as Best_Power_Prediction_Model.

Running the Experimentation:
Calls model_experimentation with the defined models and training data.
Obtains the best model, its score, and parameters.

6. Model Evaluation
Cross-Validation Function: cross_validate_and_plot

Purpose: Performs cross-validation on the best model and calculates performance metrics.

Metrics Calculated:
Mean Absolute Error (MAE)
Mean Squared Error (MSE)
R-squared (R²) score
Returns: A DataFrame with metrics for each fold.

Evaluating on Test Set:
Calculates the R² score on the training and test sets using best_model.score.

7. Model Prediction on New Data

Retrieving Future Forecasts:
Queries MetForecasts for forecasts with time > now() to get future data.
Filters to only include forecasts with the newest Source_time.

Loading the Latest Model:
Uses MlflowClient to find the latest version of Best_Power_Prediction_Model from the MLflow Model Registry.
Loads the model using mlflow.pyfunc.load_model.

Making Predictions:
Applies the CombinedDataPreprocessor to the new forecasts.
Uses the loaded model to predict power generation based on the processed features.
Outputs predictions as a DataFrame.

Example Prediction local:
Demonstrates how to make a prediction with a sample input DataFrame.

8. Model Monitoring and Retraining

Retrieving Recent Data for Evaluation:
Queries recent wind forecasts and actual power generation data for the past recent_hours (default 24 hours).
Processes and aligns the new data.

Evaluating the Model on New Data:
Makes predictions on the new data using the saved model.
Calculates performance metrics (MAE, MSE, R²) on the new data.
Logs the evaluation metrics to a new MLflow experiment named Model_Evaluation.

Deciding to Retrain the Model:
Compares the MAE on the new data with the MAE on the original test set.
If the model's performance has degraded beyond an acceptable threshold (e.g., 10% increase in MAE), proceeds to retrain.

Retraining the Model:
Combines the old and new data.
Re-splits the data using TimeSeriesSplit.
Calls model_experimentation to retrain models on the combined data.
Evaluates the retrained model.

Updating the Model in MLflow:
If the retrained model performs better, it updates the Best_Power_Prediction_Model in MLflow Model Registry.
Logs the new model's parameters and metrics.

Outcome:
If the retrained model does not improve performance, no update is made.
Prints a message indicating whether the model was updated.

Key Takeaways

Data Handling:
Efficiently retrieves and preprocesses time-series data from InfluxDB.
Aligns datasets based on common timestamps to ensure accurate modeling.

Modeling Approach:
Employs a pipeline with scaling and regression models.
Uses time-series-aware cross-validation to prevent data leakage.
Utilizes grid search for hyperparameter tuning.

Model Management with MLflow:
Tracks experiments, models, parameters, and metrics.
Registers models for easy deployment and version control.
Automates model evaluation and retraining based on performance monitoring.

Automation and Maintenance:
Implements logic to monitor model performance over time.
Automates the retraining and deployment process when performance degrades.

Usage Notes

Parameters:
days: The number of days of historical data to retrieve for training.
recent_hours: The number of recent hours to retrieve for model evaluation.

Adjustments:
The script can be modified to include more models or different hyperparameters.
Thresholds for performance degradation can be tuned as needed.

Dependencies:
Ensure that all required libraries are installed and that the MLflow tracking server is running.

Data Considerations:
The script assumes continuous availability of new forecast and power generation data.
Time zones and timestamp formats should be consistent across datasets.