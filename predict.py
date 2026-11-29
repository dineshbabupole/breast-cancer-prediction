import joblib
import pandas as pd
model=joblib.load("model.pkl")

from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

# Take one sample for demonstration
sample = pd.DataFrame(
    [data.data[0]],
    columns=data.feature_names
)

# Predict
prediction = model.predict(sample)
probability = model.predict_proba(sample)

print("Malignant probability:", probability[0][0])
print("Benign probability:", probability[0][1])
# Display result
if prediction[0] == 0:
    print("Prediction: Malignant")
else:
    print("Prediction: Benign")