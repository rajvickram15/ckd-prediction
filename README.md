CKD Classifier - Training and testing

Files added:
- `generate_sample_data.py` - generates `sample_ckd.csv` with synthetic data
- `train_ckd_model.py` - trains a RandomForest pipeline and saves `trained_ckd_pipeline.joblib`
- `requirements.txt` - required packages
- `unpickle_inspect.py` - (already present) inspects the provided `ckd_classifier.pkl`

Quick test (PowerShell):

```powershell
python .\generate_sample_data.py
python .\train_ckd_model.py --data sample_ckd.csv
```

After running, you'll find `trained_ckd_pipeline.joblib` in the same folder.
