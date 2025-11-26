import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

#LOAD DATASET
csv_path = "financial_fraud_detection_dataset.csv"
df = pd.read_csv(csv_path)

print("Data loaded. Shape:", df.shape)

#DROP IDENTIFIER COLUMNS
df = df.drop(
    [
        "transaction_id",
        "timestamp",
        "sender_account",
        "receiver_account",
        "ip_address",
        "device_hash",
    ],
    axis=1,
)

#DEFINE TARGET & FEATURES VARIABLES
y = df["is_fraud"]  # Target
X = df.drop(["is_fraud", "fraud_type"], axis=1)  # Remove fraud_type (leaks info)

#ONE-HOT ENCODE CATEGORICAL FEATURES
X = pd.get_dummies(X, drop_first=True)

print("After encoding, X shape:", X.shape)

#TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

#DECISION TREE MODEL
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, roc_auc_score
classifier = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=10,           # try smaller depth first
    class_weight="balanced",
    random_state=42,
)

classifier.fit(X_train, y_train)

#PREDICTIONS
y_pred = classifier.predict(X_test)
y_proba = classifier.predict_proba(X_test)[:, 1]

#EVALUATION
print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nACCURACY:", accuracy_score(y_test, y_pred))

print("\nROC-AUC:", roc_auc_score(y_test, y_proba))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))
