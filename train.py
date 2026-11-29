from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report,recall_score)
import joblib
import pandas as pd



data=load_breast_cancer()
X=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target
print("\nTarget distribution:")
print(pd.Series(y).value_counts())
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print("accuracy_score:-",accuracy_score(y_test,predictions))
print("recall_score:-",recall_score(y_test,predictions,pos_label=0))
print("classification_report:-",classification_report(y_test,predictions))
print("confusion_matrix:-",confusion_matrix(y_test,predictions))
joblib.dump(model,"model.pkl")
print("model succesfully saved")