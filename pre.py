import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ----------------------------
# Config
# ----------------------------
INPUT_CSV = "bank.csv"
TARGET_COL = "y"
POSITIVE_LABEL = "yes"
TEST_SIZE = 0.25
RANDOM_STATE = 42

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv(INPUT_CSV, sep=";")

# Binary target
y = (df[TARGET_COL] == POSITIVE_LABEL).astype(int)
X = df.drop(columns=[TARGET_COL])

# ----------------------------
# Train / Test Split (FIRST)
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

# ----------------------------
# Target Frequency Encoding
# ----------------------------
for col in X_train.select_dtypes(include="object").columns:
    freq_map = (
        pd.concat([X_train[col], y_train], axis=1)
        .groupby(col)[TARGET_COL]
        .mean()
    )

    X_train[col] = X_train[col].map(freq_map)
    X_test[col] = X_test[col].map(freq_map)

    # Handle unseen categories in test
    X_test[col] = X_test[col].fillna(y_train.mean())

# ----------------------------
# Normalize features
# ----------------------------
scaler = MinMaxScaler()
X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)

X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

# ----------------------------
# Save CSV files
# ----------------------------
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Saved files:")
print(" - X_train.csv")
print(" - X_test.csv")
print(" - y_train.csv")
print(" - y_test.csv")
