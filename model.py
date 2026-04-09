import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import os

# train an isolation forest model since we dont rly have perfect labels in the raw telemetry
def train_anomaly_model(df):
    model_path = "ecu_model.pkl"
    features = ["voltage", "current", "temperature"]
    X = df[features]
    
    if os.path.exists(model_path):
        # already trained
        print("loading saved model")
        model = joblib.load(model_path)
    else:
        print("start training rf model...")
        # using isolation forest which is random forest under the hood but unsupervised
        model = IsolationForest(n_estimators=100, contamination=0.03, random_state=42)
        model.fit(X)
        joblib.dump(model, model_path)
        print("model saved.")
        
    # get predictions (-1 is anomaly, 1 is normal)
    preds = model.predict(X)
    df["anomaly"] = preds
    # also add score for plotting
    df["anomaly_score"] = model.decision_function(X)
    
    return df, model
