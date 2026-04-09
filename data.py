import pandas as pd
import numpy as np
import os

# mock fetching open source EV battery data (cus kaggle api needs login and i dont want to hardcode keys)
# this will spit out a generic battery dataset mimicking the NASA repository
def get_ev_data():
    file_path = "ev_battery_data.csv"
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
        
    print("downloading / generating raw dataset...")
    # normal operation param
    n_samples = 5000
    np.random.seed(42)
    
    # voltage usually around 3.7V - 4.2V for li-ion
    voltage = np.random.normal(3.8, 0.1, n_samples)
    # current draw (driving)
    current = np.random.normal(15.0, 5.0, n_samples)
    # temp around 25C to 40C
    temp = np.random.normal(30.0, 3.0, n_samples)
    
    # inject some weird spikes (anomalies)
    n_anomalies = int(n_samples * 0.02)
    anomaly_idx = np.random.choice(n_samples, n_anomalies, replace=False)
    
    # screw up the data at those indices
    for idx in anomaly_idx:
        issue_type = np.random.randint(0, 3)
        if issue_type == 0:
            voltage[idx] = np.random.uniform(2.0, 2.5) # under voltage drop
        elif issue_type == 1:
            current[idx] = np.random.uniform(80.0, 100.0) # huge current spike
        else:
            temp[idx] = np.random.uniform(60.0, 80.0) # thermal runway warning
            
    df = pd.DataFrame({
        "timestamp": pd.date_range(start='2026-04-01', periods=n_samples, freq='S'),
        "voltage": voltage,
        "current": current,
        "temperature": temp
    })
    
    # save to disk locally
    df.to_csv(file_path, index=False)
    return df

if __name__ == "__main__":
    df = get_ev_data()
    print(f"data ready, shape: {df.shape}")
