import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time
import sys

# ==========================
# HELPER FUNCTIONS
# ==========================

def load_data(transactions_file_path, ponzi_label_file_path):
    """Load the CSV files."""
    transactions_data = pd.read_csv(transactions_file_path)
    ponzi_label_data = pd.read_csv(ponzi_label_file_path)
    return transactions_data, ponzi_label_data

def merge_datasets(transactions_data, ponzi_label_data):
    """Merge the transactions data with the Ponzi label data."""
    # Ensure that the "Contract" column is in the same format in both dataframes
    ponzi_label_data["Contract"] = ponzi_label_data["Contract"].str.lower()
    transactions_data["address_name"] = transactions_data["address_name"].str.lower()

    # Merge the transactions data with the Ponzi label data on "address_name"
    merged_data = pd.merge(transactions_data, ponzi_label_data, left_on="address_name", right_on="Contract", how="inner")

    # Fill NaN values in "Ponzi" column with 0, if present
    merged_data["Ponzi"] = merged_data["Ponzi"].fillna(0)

    # Drop unnecessary columns
    columns_to_drop = ["Contract"]
    merged_data = merged_data.drop(columns=columns_to_drop)

    return merged_data

def preprocess_data(data, reference_columns=None):
    """Preprocess the data while preserving the 'Ponzi' column."""

    # Debugging: Check initial columns
    print("Initial columns in data:", data.columns)

    # Handle missing values
    data = data.fillna(0)

    # Convert the "value" column to a numerical type
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    # Drop unnecessary columns (updated for the new dataset format)
    columns_to_drop = ["blockNumber", "timeStamp"]
    if "Ponzi" in columns_to_drop:  # Ensure "Ponzi" is not accidentally included
        columns_to_drop.remove("Ponzi")
    data = data.drop(columns=columns_to_drop)

    # Debugging: Check columns after dropping unnecessary columns
    print("Columns after dropping unnecessary columns:", data.columns)

    # Convert categorical columns to numerical values
    categorical_columns = ["hash", "from", "to", "type", "traceId", "address_name"]
    data = pd.get_dummies(data, columns=categorical_columns)

    # Debugging: Check columns after one-hot encoding
    print("Columns after one-hot encoding:", data.columns)

    # Handle any remaining missing values after conversion
    data = data.fillna(0)

    # Preserve the 'Ponzi' column separately
    ponzi_column = None
    if "Ponzi" in data.columns:
        ponzi_column = data["Ponzi"]
        data = data.drop(columns=["Ponzi"])

    # Align columns with the reference dataset if provided
    if reference_columns is not None:
        # Identify the missing columns
        missing_cols = [col for col in reference_columns if col not in data.columns]

        # Create a DataFrame for the missing columns, filled with 0
        missing_data = pd.DataFrame(0, index=data.index, columns=missing_cols)

        # Concatenate the current DataFrame with the missing columns
        data = pd.concat([data, missing_data], axis=1)

        # Ensure the column order matches the reference dataset
        data = data[reference_columns]

    # Debugging: Check columns after alignment
    print("Columns after aligning with reference columns:", data.columns)

    # Add the 'Ponzi' column back to the dataset, if it was preserved
    if ponzi_column is not None:
        data["Ponzi"] = ponzi_column

    # Ensure the "Ponzi" column is still present
    if "Ponzi" not in data.columns:
        raise ValueError("The 'Ponzi' column is missing after preprocessing!")

    return data

def train_model(X_train, y_train):
    """Train the Random Forest model."""
    model = RandomForestClassifier(random_state=42)

    # Set up K-Fold Cross-Validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)  # 5-fold cross-validation

    # Evaluate the model using cross-validation
    scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='accuracy')
    print(f'Cross-Validation Accuracy: {scores.mean():.4f} ± {scores.std():.4f}')

    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the model on the test set and return various metrics."""
    # Get predicted classes
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_prob)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC: {auc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Ponzi', 'Ponzi'], yticklabels=['Not Ponzi', 'Ponzi'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.show()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', label='ROC Curve (area = {:.2f})'.format(auc))
    plt.plot([0, 1], [0, 1], color='red', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.show()

# ==========================
# MAIN FUNCTION
# ==========================
if __name__ == "__main__":
    log_file_path = r'C:\\Users\\user\\Downloads\\rf_output_log.txt'
    sys.stdout = open(log_file_path, 'w')
    sys.stderr = sys.stdout

    try:
        # Paths for the transaction file and Ponzi label file
        transactions_file_path = r'C:\\Users\\user\\Downloads\\train_internal_transactions.csv'
        ponzi_label_file_path = r'C:\\Users\\user\\Downloads\\train_label.csv'

        # Load the data
        transactions_data, ponzi_label_data = load_data(transactions_file_path, ponzi_label_file_path)

        # Merge the datasets
        merged_data = merge_datasets(transactions_data, ponzi_label_data)
        print("Step: After merging datasets")
        print(merged_data.columns)

        # Preprocess the data
        preprocessed_data = preprocess_data(merged_data)

        print("Step: After preprocessing data")
        print(preprocessed_data.columns)

        # Define features (X) and target variable (y)
        X = preprocessed_data.drop(["Ponzi"], axis=1)  # Features
        y = preprocessed_data["Ponzi"].astype(int)  # Target variable

        print("Step: Before evaluation")
        print(X.columns)

        # Ensure that both classes are present in the target variable
        if len(y.unique()) != 2:
            raise ValueError(f"Expected 2 classes in the target variable, but got {len(y.unique())} classes: {y.unique()}")

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        start_train_time = time.time()

        # Train the model
        model = train_model(X_train, y_train)

        end_train_time = time.time()
        print(f"Total training time: {end_train_time - start_train_time:.2f} seconds")

        # Evaluate the model on the test set
        evaluate_model(model, X_test, y_test)

        # Paths for the new transaction file and its labels
        new_transactions_file_path = r'C:\\Users\\user\\Downloads\\test_internal_transactions.csv'
        new_ponzi_label_file_path = r'C:\\Users\\user\\Downloads\\test_label.csv'

        # Load the new data
        new_transactions_data, new_ponzi_label_data = load_data(new_transactions_file_path, new_ponzi_label_file_path)

        # Merge the new datasets
        new_merged_data = merge_datasets(new_transactions_data, new_ponzi_label_data)

        # Preprocess the new data, aligning features with the training data
        new_preprocessed_data = preprocess_data(new_merged_data, reference_columns=X_train.columns)

        print("Step: After merging datasets")
        print(new_merged_data.columns)

        print("Step: After preprocessing data")
        print(new_preprocessed_data.columns)

        # Define features (X_new) and target variable (y_new) for the new data
        X_new = new_preprocessed_data.drop(["Ponzi"], axis=1)  # Features
        y_new = new_preprocessed_data["Ponzi"].astype(int)  # Target variable

        print("Step: Before evaluation")
        print(X_new.columns)

        # Ensure that both classes are present in the target variable for the new data
        if len(y_new.unique()) != 2:
            raise ValueError(f"Expected 2 classes in the target variable, but got {len(y_new.unique())} classes: {y_new.unique()}")

        # Evaluate the model on the new dataset
        print("\nEvaluating the model on the new dataset...")
        evaluate_model(model, X_new, y_new)

    except Exception as e:
        print(f"An error occurred: {e}")

    finally:
        # Close the log file and reset stdout/stderr to their default values
        sys.stdout.close()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        print(f"Log file has been saved to: {log_file_path}")