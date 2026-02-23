import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import SelectKBest, chi2
from scipy.sparse import csr_matrix

def load_data(transactions_file_path, ponzi_label_file_path):
    """Load the CSV files."""

    transactions_data = pd.read_csv(transactions_file_path)
    ponzi_label_data = pd.read_csv(ponzi_label_file_path)
    return transactions_data, ponzi_label_data

def merge_datasets(transactions_data, ponzi_label_data):
    """Merge the transactions data with the Ponzi label data."""

    # Ensure that the "contractAddress" column is in the same format in both dataframes
    ponzi_label_data["contractAddress"] = ponzi_label_data["contractAddress"].str.lower()
    transactions_data["address_name"] = transactions_data["address_name"].str.lower()

    # Merge the transactions data with the Ponzi label data on "address_name" columns
    merged_data = pd.merge(transactions_data, ponzi_label_data, left_on="address_name", right_on="contractAddress", how="inner")

    # Fill NaN values in "Ponzi" columns with 0
    merged_data["Ponzi"] = merged_data["Ponzi"].fillna(0)

    # Drop unnecessary columns
    columns_to_drop = ["contractAddress"]
    merged_data = merged_data.drop(columns=columns_to_drop)

    return merged_data

def preprocess_data(data):
    """Preprocess the data."""

    # Handle missing values
    data = data.fillna(0)

    # Convert the "value" column to a numerical type
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    # Drop unnecessary columns
    columns_to_drop = ["blockNumber", "timeStamp"]
    data = data.drop(columns=columns_to_drop)

    # Convert categorical columns to numerical values
    categorical_columns = ["hash", "from", "to", "value", "gas", "gasUsed", "isError", "type", "traceId", "address_name"]
    data = pd.get_dummies(data, columns=categorical_columns)

    # Handle any remaining missing values after conversion
    data = data.fillna(0)

    # Rename columns to ensure they only contain valid characters
    data.columns = data.columns.str.replace("[", "_").str.replace("]", "_").str.replace("<", "_").str.replace(">", "_").str.replace(",", "_")

    return data

def train_model(X, y):
    """Train the XGBoost model."""

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Convert to sparse matrix
    X_train_sparse = csr_matrix(X_train)
    X_test_sparse = csr_matrix(X_test)

    # Define a pipeline with scaling, feature selection, and XGBoost
    pipeline = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),  # with_mean=False for sparse matrix
        ("selector", SelectKBest(chi2, k=100)),  # Select top 100 features
        ("xgb", xgb.XGBClassifier())
    ])

    # Define parameter grid for GridSearchCV
    param_grid = {
        "xgb__n_estimators": [100, 200],
        "xgb__max_depth": [3, 5, 7],
        "xgb__learning_rate": [0.01, 0.1, 0.2],
        "xgb__reg_alpha": [0, 0.1, 0.5],
        "xgb__reg_lambda": [1, 1.5, 2]
    }

    # Perform GridSearchCV with cross-validation
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    grid_search.fit(X_train_sparse, y_train)

    # Get the best model
    best_model = grid_search.best_estimator_

    # # Initialize the XGBoost classifier
    # model = xgb.XGBClassifier()

    # # Train the model on the training data
    # model.fit(X_train, y_train)

    # Make predictions on the test data
    y_pred = best_model.predict(X_test_sparse)

    # Evaluate the model's performance
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    transactions_file_path = "combined_internal_transactions.csv"
    ponzi_label_file_path = "Ponzi_label.csv"

    # Load the data
    transactions_data, ponzi_label_data = load_data(transactions_file_path, ponzi_label_file_path)

    # Merge the datasets
    merged_data = merge_datasets(transactions_data, ponzi_label_data)

    # Preprocess the data
    preprocessed_data = preprocess_data(merged_data)
    
    # Define features (X) and target variable (y)
    X = preprocessed_data.drop(["Ponzi"], axis=1)  # Features
    y = preprocessed_data["Ponzi"]  # Target variable

    # Ensure that both classes are present in the target variable
    if len(y.unique()) != 2:
        raise ValueError(f"Expected 2 classes in the target variable, but got {len(y.unique())} classes: {y.unique()}")

    # Train the model
    train_model(X, y)