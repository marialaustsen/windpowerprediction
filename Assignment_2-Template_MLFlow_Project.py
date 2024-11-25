########################################################################################################################
# IMPORTS
# You absolutely need these
from influxdb import InfluxDBClient
import mlflow
from mlflow.tracking import MlflowClient

# You will probably need these
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from pandas.plotting import scatter_matrix
# This are for example purposes. You may discard them if you don't use them.
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
from urllib.parse import urlparse

mlflow.set_tracking_uri("http://127.0.0.1:5001")

## Step 1: The Data

### Getting the data with InfluxDB

"""
The data is stored in an InfluxDB (https://www.influxdata.com/), which is a non-relational time-series database. InfluxDB can be queried using InfluxQL
(https://docs.influxdata.com/influxdb/v1.8/query_language/spec/), a "SQL-like" query language for time-series data. InfluxDB does not have tables with rows and columns,
instead data is stored in measurements with fields and tags.

NOTE: You don't need to know much about InfluxDB syntax, but if you are interested, feel free to browse around the documentation (https://docs.influxdata.com/).
The data for this assignment is stored in a database, with one table for the weather data and another for the power generation data. To do this, we first need to
create an instance of the InfluxDB Client, that will allow us to query the needed data. Let's see how this is done.

"""

####### Data Retrieval: Connects to an InfluxDB database to retrieve historical power generation data and weather forecasts. #######

# Set the needed parameters to connect to the database
### THIS SHOULD NOT BE CHANGED ###
settings = {
    'host': 'influxus.itu.dk',
    'port': 8086,
    'username': 'lsda',
    'password': 'icanonlyread'
    }

# Create an InfluxDB Client instance and select the orkney database
### YOU DON'T NEED TO CHANGE ANYTHING HERE ###
client = InfluxDBClient(host=settings['host'], port=settings['port'], username=settings['username'], password=settings['password'])
client.switch_database('orkney')

## Function to tranform the InfluxDB resulting set into a Dataframe
### YOU DON'T NEED TO CHANGE ANYTHING HERE ###
def set_to_dataframe(resulting_set):
    
    values = resulting_set.raw["series"][0]["values"]
    columns = resulting_set.raw["series"][0]["columns"]
    df = pd.DataFrame(values, columns=columns).set_index("time")
    df.index = pd.to_datetime(df.index) # Convert to datetime-index

    return df

days = 180 # -> You can change this to get any other range of days

### YOU DON'T NEED TO CHANGE ANYTHING HERE ###
power_set = client.query(
    "SELECT * FROM Generation where time > now()-"+str(days)+"d"
    ) # Query written in InfluxQL. We are retrieving all generation data from 180 days back.

# Get the last 180 days of weather forecasts with the shortest lead time
wind_set  = client.query(
    "SELECT * FROM MetForecasts where time > now()-"+str(days)+"d and time <= now() and Lead_hours = '1'"
    ) # Query written in InfluxQL. We are retrieving all weather forecast data from 90 days back and with 1 lead hour.

power_df = set_to_dataframe(power_set)
wind_df = set_to_dataframe(wind_set)

####### Data Preprocessing: Processes and cleans the data, handling missing values and encoding categorical variables. #######

# Define the data preprocessor
class CombinedDataPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        # Define the mapping for categorical transformation
        self.direction_to_degrees = {
            'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5,
            'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
            'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
            'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5
        }

    def fit(self, X, y=None):
        return self  # No fitting required

    def transform(self, X, y=None):
        # Process wind data: resample numeric and categorical columns
        wind_numeric = X[['Speed']]
        wind_numeric_resampled = wind_numeric.resample('h').mean().interpolate(method='linear')
        
        wind_categorical = X[['Direction']]
        wind_categorical_resampled = wind_categorical.resample('h').ffill()
        
        # Map direction to degrees, then calculate sine and cosine for cyclic representation
        wind_categorical_resampled['Direction_degrees'] = wind_categorical_resampled['Direction'].map(self.direction_to_degrees)
        wind_categorical_resampled['Direction_radians'] = np.deg2rad(wind_categorical_resampled['Direction_degrees'])
        wind_categorical_resampled['Direction_sin'] = np.sin(wind_categorical_resampled['Direction_radians'])
        wind_categorical_resampled['Direction_cos'] = np.cos(wind_categorical_resampled['Direction_radians'])
        
        # Combine numeric and categorical resampled data
        wind_resampled = pd.concat([wind_numeric_resampled, wind_categorical_resampled], axis=1)
        
        # Outlier removal for 'Speed' using IQR
        Q1 = wind_resampled['Speed'].quantile(0.25)
        Q3 = wind_resampled['Speed'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        filtered_df = wind_resampled[(wind_resampled['Speed'] >= lower_bound) & (wind_resampled['Speed'] <= upper_bound)]
      
        features = filtered_df[['Speed', 'Direction_sin', 'Direction_cos']]
   
        # Return transformed features
        return features
    
# Instantiate the data preprocessor
data_preprocessor = CombinedDataPreprocessor()

# Assume 'wind_df' is a DataFrame with columns 'Speed', 'Direction', and a datetime index
# Assume 'power_df' is a DataFrame with column 'Total' and a datetime index

# Process the wind data
X_processed = data_preprocessor.transform(wind_df)

# Display the head of wind_df
print(wind_df.head())

# Process the power data
y_resample = power_df.resample('h').mean()["Total"]  # Process target separately

# Step 1: Identify the common time index
common_index = X_processed.index.intersection(y_resample.index)

# Step 2: Reindex both DataFrames to the common time index
X_aligned = X_processed.reindex(common_index)
y_aligned = y_resample.reindex(common_index)

# Step 3: Concatenate aligned DataFrames
combined_df = pd.concat([X_aligned, y_aligned], axis=1)

# Display the combined DataFrame
print(combined_df.head())

# Remove any rows with missing values
combined_df.dropna(inplace=True)

# Split into features and target
X = combined_df[["Speed", "Direction_sin", "Direction_cos"]]
y = combined_df["Total"]

# Use TimeSeriesSplit to create training and test sets
tscv = TimeSeriesSplit(n_splits=5)
splits = list(tscv.split(X))

# Use the last fold as the test set
train_indices = splits[-1][0]
test_indices = splits[-1][1]

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]
y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Define models and their respective hyperparameters
models_with_params = [
    {
        "name": "LinearRegression",
        "estimator": LinearRegression(),
        "param_grid" : {
            'feature_selection__k': [1, 2, 3],  # Set k to values <= n_features
        }
    },
    {
        "name": "DecisionTreeRegressor",
        "estimator": DecisionTreeRegressor(),
        "param_grid": {
            "model__max_depth": [3, 5, 7, 9, 11],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4]
        }
    },
    {
        "name": "RandomForestRegressor",
        "estimator": RandomForestRegressor(),
        "param_grid": {
            "model__max_depth": [3, 5, 7, 9, 11],
            "model__n_estimators": [50, 100, 150, 200],
            "model__min_samples_split": [2, 5, 10, 20]
        }
    }
]

####### Model Training and Selection: Trains multiple regression models using cross-validation in grid search and selects the best model based on performance metrics. #######


# Model_experimentation function with feature importance analysis
def model_experimentation(models_with_params, X_train, y_train):
    mlflow.sklearn.autolog()
    all_results = []
    best_overall_score = float('inf')
    best_overall_model = None
    best_overall_name = ''
    best_overall_params = {}
    
    #tscv = TimeSeriesSplit(n_splits=5)
    
    for m in models_with_params:
        steps = []
        if m["name"] == "LinearRegression":
            steps.append(("scaler", StandardScaler()))
            steps.append(("feature_selection", SelectKBest(score_func=f_regression, k=3)))
        steps.append(("model", m["estimator"]))
        pipeline = Pipeline(steps)


        #mlflow.set_experiment(m["name"])
        mlflow.set_experiment("All_Models_Comparison")

        with mlflow.start_run(run_name=f"Experiment_{m['name']}"):
            param_grid = m.get("param_grid", {})
            grid_search = GridSearchCV(
                pipeline,
                param_grid=param_grid,
                scoring="neg_mean_absolute_error",
                cv=tscv
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = -grid_search.best_score_

            mlflow.log_params(best_params)
            mlflow.log_metric("Best_Score_MAE", best_score)
            mlflow.sklearn.log_model(best_model, artifact_path="model")

            # Feature importance analysis
            model_estimator = best_model.named_steps['model']
            importances = None
            feature_names = X_train.columns  # Initial feature names

            if 'feature_selection' in best_model.named_steps:
                # Get the mask of selected features
                feature_selector = best_model.named_steps['feature_selection']
                mask = feature_selector.get_support()
                # Get the names of selected features
                feature_names = X_train.columns[mask]

            if hasattr(model_estimator, 'feature_importances_'):
                importances = model_estimator.feature_importances_
            elif hasattr(model_estimator, 'coef_'):
                importances = model_estimator.coef_
                if importances.ndim > 1:
                    importances = importances.ravel()  # Flatten the array if necessary

            if importances is not None:
                # Create a DataFrame for feature importances
                feature_importances = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                })
                # Sort features by importance
                feature_importances = feature_importances.sort_values(by='Importance', ascending=False)

                # Log feature importances to MLflow
                mlflow.log_text(feature_importances.to_csv(index=False), "feature_importances.csv")

                print(f"Feature importances for {m['name']}:")
                print(feature_importances)
            else:
                print(f"Model '{m['name']}' does not provide feature importances.")

            all_results.append({
                "model": m["name"],
                "best_params": best_params,
                "best_score": best_score
            })
            
            if best_score < best_overall_score:
                best_overall_score = best_score
                best_overall_model = best_model
                best_overall_name = m["name"]
                best_overall_params = best_params

    # Register / save the best overall model 
    mlflow.set_experiment("Best_Of_Model")
    with mlflow.start_run(run_name="Register_Best_Model"):
        mlflow.log_params(best_overall_params)
        mlflow.log_metric("Best_Score_MAE", best_overall_score)
        mlflow.sklearn.log_model(
            sk_model=best_overall_model,
            artifact_path="model",
            registered_model_name="Best_Power_Prediction_Model"
        )
        print(f"Best overall model '{best_overall_name}' registered in MLflow as 'Best_Power_Prediction_Model'.")

    return pd.DataFrame(all_results), best_overall_model, best_overall_score, best_overall_name, best_overall_params


# Run model experimentation
results_df, best_model, best_score, best_model_name, best_model_params = model_experimentation(models_with_params, X_train, y_train)

print("Results for model experimentation", results_df)

####### Model Evaluation: Evaluates the selected model using cross-validation and calculates performance metrics. #######

def cross_validate_and_plot(best_model, X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    metrics_list = []

    mlflow.set_experiment("Cross_Validation_Evaluation")
    with mlflow.start_run(run_name="Cross_Validate_and_Plot"):
        for fold, (train_index, test_index) in enumerate(tscv.split(X), start=1):
            # Clone the model to avoid overwriting
            model_clone = clone(best_model)
            X_train_fold, X_test_fold = X.iloc[train_index], X.iloc[test_index]
            y_train_fold, y_test_fold = y.iloc[train_index], y.iloc[test_index]

            model_clone.fit(X_train_fold, y_train_fold)
            y_pred = model_clone.predict(X_test_fold)
            y_train_pred = model_clone.predict(X_train_fold)

            # Calculate metrics
            train_mae = mean_absolute_error(y_train_fold, y_train_pred)
            test_mae = mean_absolute_error(y_test_fold, y_pred)
            train_mse = mean_squared_error(y_train_fold, y_train_pred)
            test_mse = mean_squared_error(y_test_fold, y_pred)
            train_r2 = r2_score(y_train_fold, y_train_pred)
            test_r2 = r2_score(y_test_fold, y_pred)

            metrics_list.append({
                "Fold": fold,
                "Train MAE": train_mae,
                "Test MAE": test_mae,
                "Train MSE": train_mse,
                "Test MSE": test_mse,
                "Train R2": train_r2,
                "Test R2": test_r2
            })

            # Plot actual vs. predicted values for the test set of the current fold
            plt.figure(figsize=(12, 6))
            plt.plot(y_test_fold.index, y_test_fold, label='Actual', color='blue', linewidth=2)
            plt.plot(y_test_fold.index, y_pred, label='Predicted', color='red', linestyle='--', linewidth=2)
            plt.legend()
            plt.xlabel('Time')
            plt.ylabel('Power Generation')
            plt.title(f'Actual vs. Predicted Power Generation - Fold {fold}')
            plt.tight_layout()

            # Log the plot to MLflow
            plot_name = f"actual_vs_predicted_fold_{fold}.png"
            mlflow.log_figure(plt.gcf(), plot_name)

            # Close the figure to free memory
            plt.close()

            # Log metrics for the current fold
            mlflow.log_metrics({
                f"Train MAE Fold {fold}": train_mae,
                f"Test MAE Fold {fold}": test_mae,
                f"Train MSE Fold {fold}": train_mse,
                f"Test MSE Fold {fold}": test_mse,
                f"Train R2 Fold {fold}": train_r2,
                f"Test R2 Fold {fold}": test_r2
            })

    return pd.DataFrame(metrics_list)




# Cross-validate and plot the best model
metrics_df = cross_validate_and_plot(best_model, X, y, n_splits=5)
print("Results for metrics", metrics_df)

print("Best model score for train", best_model.score(X_train, y_train))

print("Best model score for test", best_model.score(X_test, y_test))

########  Get all future forecasts regardless of lead time ######## 

forecasts = client.query(
    "SELECT * FROM MetForecasts where time > now()") # Query written in InfluxQL

# Transform the result set into a dataframe
forecasts = set_to_dataframe(forecasts)

# Limit to only the newest source time, so we have the latest forecast only
newest_forecasts = forecasts.loc[forecasts["Source_time"] == forecasts["Source_time"].max()].copy()

newest_forecasts.head()

########  Load the latest model version ######## 

mlflow_client = MlflowClient()

# Since stages are being deprecated, retrieve the latest version using the search method
latest_versions = mlflow_client.search_model_versions(f"name='Best_Power_Prediction_Model'")
latest_version_info = max(latest_versions, key=lambda mv: int(mv.version))
model_version = latest_version_info.version
model = mlflow.pyfunc.load_model(model_uri=f"models:/Best_Power_Prediction_Model/{model_version}")
print("Model", model)
print("Best model", best_model)
print("Best score", best_score)


######## Transform new data ######## 

# Use the existing data_preprocessor instance and transform new data
processed_forecasts = data_preprocessor.transform(newest_forecasts)

print("Processed forecasts", processed_forecasts)

######## Model Prediction: Loads the latest model from MLflow to make predictions on new weather forecast data. ########

# Use the loaded model for prediction on preprocessed new data
predictions = model.predict(processed_forecasts[["Speed", "Direction_sin", "Direction_cos"]])


# Transform the predictions array for total to a Pandas DataFrame
predictions = pd.DataFrame(predictions, index=processed_forecasts.index, columns=["Total"])

print("Power Predictions", predictions)

######## Local test of Power Prediction ######## 
# Prepare input data, similar to when testing prediction in terminal
data = {"columns": ["Speed", "Direction_sin", "Direction_cos"], 
        "data": [[3.725333, 0.707107, 0.707107]]}

input_df = pd.DataFrame(data["data"], columns=data["columns"])

# Make prediction
prediction_one = model.predict(input_df)

print("Power Predictionnew", prediction_one)

"""
You might want to think how to systematically test your model with new data, 
compare with the metrics of the best saved model, and update your model if 
necessary. 
"""
###### Model Monitoring and Retraining: Evaluates the model on new train and test data, and if performance degrades, retrains the model and updates it in MLflow.#######

# Define function for model monitoring and retraining

def monitor_and_retrain_model(
    model, best_model, X, y, X_test, y_test, tscv, performance_degradation_threshold=1.1
):
    # Define the time range for recent data retrieval
    recent_days = 7  # You can adjust this value as needed

    # Retrieve wind forecasts that correspond to the power data times
    new_wind_set = client.query(
        f"SELECT * FROM MetForecasts WHERE time > now() - {recent_days}d AND Lead_hours = '1'"
    )
    # Retrieve recent power data (past)
    new_power_set = client.query(
        f"SELECT * FROM Generation WHERE time > now() - {recent_days}d"
    )

    # Transform the result sets into dataframes
    new_wind_df = set_to_dataframe(new_wind_set)
    new_power_df = set_to_dataframe(new_power_set)

    # Step 2: Preprocess the New Data
    # Process wind data
    new_X_processed = data_preprocessor.transform(new_wind_df)

    # Process power data
    new_y_resample = new_power_df.resample('h').mean()["Total"]

    # Align the indices
    new_common_index = new_X_processed.index.intersection(new_y_resample.index)
    new_X_aligned = new_X_processed.reindex(new_common_index)
    new_y_aligned = new_y_resample.reindex(new_common_index)

    # Combine and clean the data
    new_combined_df = pd.concat([new_X_aligned, new_y_aligned], axis=1)
    new_combined_df.dropna(inplace=True)

    # Split into features and target
    new_X = new_combined_df[["Speed", "Direction_sin", "Direction_cos"]]
    new_y = new_combined_df["Total"]

    # Step 3: Make Predictions with the Saved Model
    new_predictions = model.predict(new_X)

    # Step 4: Evaluate the Model
    mae_new = mean_absolute_error(new_y, new_predictions)
    mse_new = mean_squared_error(new_y, new_predictions)
    r2_new = r2_score(new_y, new_predictions)

    print(f"New Data MAE: {mae_new}, MSE: {mse_new}, R2: {r2_new}")

    # Calculate MAE on the original test set for comparison
    y_test_pred = best_model.predict(X_test)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    print(f"Model MAE on test set: {mae_test}")

    # Log evaluation metrics on new data
    mlflow.set_experiment("Model_Evaluations")
    with mlflow.start_run(run_name="Evaluate_on_New_Data"):
        mlflow.log_metric("New Data MAE", mae_new)
        mlflow.log_metric("New Data MSE", mse_new)
        mlflow.log_metric("New Data R2", r2_new)

        # Plot actual vs. predicted values
        plt.figure(figsize=(12, 6))
        plt.plot(new_y.index, new_y, label='Actual', color='blue', linewidth=2)
        plt.plot(new_y.index, new_predictions, label='Predicted', color='red', linestyle='--', linewidth=2)
        plt.legend()
        plt.xlabel('Time')
        plt.ylabel('Power Generation')
        plt.title('Actual vs. Predicted Power Generation on New Data')
        plt.tight_layout()

        # Log the plot to MLflow
        mlflow.log_figure(plt.gcf(), "actual_vs_predicted.png")

        # Close the figure to free memory
        plt.close()

    # Step 5: Compare performance and decide whether to update the model
    if mae_new > mae_test * performance_degradation_threshold:
        print("Model performance has degraded on new data. Retraining the model.")

        # Ensure no data leakage by defining the cutoff point
        cutoff_date = new_X.index.min()
        combined_X_train = X[X.index < cutoff_date]
        combined_y_train = y[y.index < cutoff_date]

        # Combine old training data with new data before the cutoff
        X_train_new = pd.concat([combined_X_train, new_X[new_X.index < cutoff_date]])
        y_train_new = pd.concat([combined_y_train, new_y[new_y.index < cutoff_date]])

        # Use data after the cutoff as the new test set
        X_test_new = new_X[new_X.index >= cutoff_date]
        y_test_new = new_y[new_y.index >= cutoff_date]

        # Retrain the model
        results_df_new, best_model_new, best_score_new, best_model_name_new, best_model_params_new = model_experimentation(
            models_with_params, X_train_new, y_train_new
        )

        # Evaluate the retrained model
        y_pred_new = best_model_new.predict(X_test_new)
        mae_test_new = mean_absolute_error(y_test_new, y_pred_new)
        print(f"Retrained Model Test MAE: {mae_test_new}")

        # Decide whether to update the model based on the new test MAE
        if mae_test_new < mae_test:
            print("Retrained model performs better. Updating the model in MLflow.")

            # Log the retrained model to MLflow
            mlflow.set_experiment("Best_Of_Model")
            with mlflow.start_run(run_name="Retrained_Best_Model"):
                mlflow.log_params(best_model_new.get_params())
                mlflow.log_metric("Test MAE", mae_test_new)
                mlflow.sklearn.log_model(
                    sk_model=best_model_new,
                    artifact_path="model",
                    registered_model_name="Best_Power_Prediction_Model"
                    # Include versioning or staging if needed
                )
                print("Updated model saved to MLflow!")
        else:
            print("Retrained model did not improve performance. No update made.")
    else:
        print("Current model performs well on new data. No retraining needed.")

# Call the function
monitor_and_retrain_model(
    model=model,
    best_model=best_model,
    X=X,
    y=y,
    X_test=X_test,
    y_test=y_test,
    tscv=tscv,
    performance_degradation_threshold=1.1
)