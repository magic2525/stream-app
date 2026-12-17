"""
Train the Titanic survival classifier (Project 4) and save it for the Streamlit app (Project 5).

Run:  python train_model.py
Creates: model.joblib
Uses the same settings as the Project 4 notebook so results match:
  columns survived/pclass/sex/age/fare, dropna, sex female=1/male=0,
  80/20 stratified split (random_state=42), DecisionTreeClassifier(max_depth=4, random_state=42).
"""
import joblib
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Feature ORDER matters: the app must build its input row in exactly this order.
FEATURES = ["pclass", "sex", "age", "fare"]

df = sns.load_dataset("titanic")[["survived"] + FEATURES].dropna()
df["sex"] = (df["sex"] == "female").astype(int)

X, y = df[FEATURES], df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.3f}")

joblib.dump(model, "model.joblib")
print("Saved model.joblib | feature order:", list(model.feature_names_in_))
