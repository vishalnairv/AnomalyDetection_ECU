# EV ECU Anomaly Detector

simple streamlit app to find weird behaviour in electric vehicle battery metrics. 

i couldnt directly fetch kaggle datasets via python so the data.py mocks the structure of the open source NASA/Kaggle lithium ion datasets (voltage, current, temp). then it uses an isolation forest (unsupervised random forest style alg) to find where the signal goes out of bounds.

### How to use
make sure u got the requirements
```bash
pip install -r requirements.txt
```

then launch UI
```bash
streamlit run app.py
```
