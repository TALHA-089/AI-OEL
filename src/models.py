import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, silhouette_score, r2_score, mean_squared_error, mean_absolute_error
import numpy as np
import os

from preprocessing import load_and_preprocess

def train_and_serialize():
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Load processed data
    (Xc_train, Xc_test, yc_train, yc_test, 
     Xr_train, Xr_test, yr_train, yr_test, 
     scaler_class, scaler_reg, le, class_cols, reg_cols) = load_and_preprocess()
    
    print("\n--- Training Decision Tree (Classification) ---")
    dt_classifier = DecisionTreeClassifier(random_state=42)
    dt_classifier.fit(Xc_train, yc_train)
    preds = dt_classifier.predict(Xc_test)
    print(f"Test Accuracy: {accuracy_score(yc_test, preds):.4f}")
    joblib.dump(dt_classifier, 'models/decision_tree.pkl')
    
    print("\n--- Training K-Means (Clustering) ---")
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(Xc_train)
    test_clusters = kmeans.predict(Xc_test)
    print(f"Silhouette Score (Test): {silhouette_score(Xc_test, test_clusters):.4f}")
    joblib.dump(kmeans, 'models/clustering.pkl')
    
    print("\n--- Training Linear Regression (Prediction) ---")
    lin_reg = LinearRegression()
    lin_reg.fit(Xr_train, yr_train)
    yield_preds = lin_reg.predict(Xr_test)
    print(f"Test R2 Score: {r2_score(yr_test, yield_preds):.4f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(yr_test, yield_preds)):.4f}")
    print(f"Test MAE: {mean_absolute_error(yr_test, yield_preds):.4f}")
    joblib.dump(lin_reg, 'models/linear_regression.pkl')
    
    # Serialize the scalers and encoders! 
    # We need these for the GUI to scale new user input correctly.
    joblib.dump(scaler_class, 'models/scaler_class.pkl')
    joblib.dump(scaler_reg, 'models/scaler_reg.pkl')
    joblib.dump(le, 'models/label_encoder.pkl')
    
    print("\n[SUCCESS] All models and preprocessing objects serialized to /models/")

if __name__ == "__main__":
    train_and_serialize()