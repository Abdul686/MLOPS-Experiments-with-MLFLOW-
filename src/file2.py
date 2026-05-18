# import mlflow
# import mlflow.sklearn
# from sklearn.datasets import load_wine
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, confusion_matrix
# import matplotlib.pyplot as plt
# import seaborn as sns

# import dagshub
# dagshub.init(repo_owner='khanabdullah07072', repo_name='MLOPS-Experiments-with-MLFLOW-', mlflow=True)

# mlflow.set_tracking_uri("https://dagshub.com/khanabdullah07072/MLOPS-Experiments-with-MLFLOW-.mlflow")

# # Load Wine dataset
# wine = load_wine()
# X = wine.data
# y = wine.target

# # Train test split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# # Define the params for RF model
# max_depth = 10
# n_estimators = 5

# # Mention your experiment below
# mlflow.set_experiment('YT-MLOPS-Exp1')

# with mlflow.start_run():
#     rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
#     rf.fit(X_train, y_train)

#     y_pred = rf.predict(X_test)
#     accuracy = accuracy_score(y_test, y_pred)

#     mlflow.log_metric('accuracy', accuracy)
#     mlflow.log_param('max_depth', max_depth)
#     mlflow.log_param('n_estimators', n_estimators)

#     # Creating a confusion matrix plot
#     cm = confusion_matrix(y_test, y_pred)
#     plt.figure(figsize=(6,6))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
#     plt.ylabel('Actual')
#     plt.xlabel('Predicted')
#     plt.title('Confusion Matrix')

#     # save plot
#     plt.savefig("Confusion-matrix.png")

#     # log artifacts using mlflow
#     mlflow.log_artifact("Confusion-matrix.png")
#     mlflow.log_artifact(__file__)

#     # tags
#     mlflow.set_tags({"Author": 'Vikash', "Project": "Wine Classification"})

#     # Log the model
#     mlflow.sklearn.log_model(rf, "Random-Forest-Model")

#     print(accuracy)

import mlflow
import mlflow.sklearn
import os
import sys
import tempfile
from pathlib import Path
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_TEMP_DIR = PROJECT_ROOT / ".tmp"
LOCAL_TEMP_DIR.mkdir(exist_ok=True)
os.environ["TMP"] = str(LOCAL_TEMP_DIR)
os.environ["TEMP"] = str(LOCAL_TEMP_DIR)
tempfile.tempdir = str(LOCAL_TEMP_DIR)

import dagshub
dagshub.init(repo_owner='khanabdullah07072', repo_name='MLOPS-Experiments-with-MLFLOW-', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/khanabdullah07072/MLOPS-Experiments-with-MLFLOW-.mlflow")

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define the params for RF model
max_depth = 10
n_estimators = 10

# Mention your experiment below
mlflow.set_experiment('AK-MLOps-Exp1') # This line of code is responsible for adding whole thing in the mentioned "Experiment name" if by default it is not present it will create with the provided name

with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric('accuracy', accuracy)
    mlflow.log_param('max_depth', max_depth)
    mlflow.log_param('n_estimators', n_estimators)

    # creatin a confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')

    # Save Plot
    plt.savefig("Confusion-matric.png")

    # log artifacts using mlflow
    mlflow.log_artifact("Confusion-matric.png")
    mlflow.log_artifact(Path(__file__).resolve(), artifact_path="source_code")

    # Tags
    mlflow.set_tags({"Author": "A Khan", "Project": "Wine classification"})

    # Log and register the model
    mlflow.sklearn.log_model(
        sk_model=rf,
        name="Random-Forest-Model",
        registered_model_name="Wine-Random-Forest-Classifier",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
        tags={"Author": "A Khan", "Project": "Wine classification"},
    )

    print("The Accuracy is :", accuracy)
    
