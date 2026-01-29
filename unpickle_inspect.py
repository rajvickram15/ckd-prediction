import pickle
import joblib
import pickletools
import sys
import os
from pprint import pprint

PICKLE_PATH = os.path.join(os.path.dirname(__file__), 'ckd_classifier.pkl')
OUT_SUMMARY = os.path.join(os.path.dirname(__file__), 'unpickle_summary.txt')

summary_lines = []

summary_lines.append(f"Inspecting: {PICKLE_PATH}")

# Show basic file info
try:
    st = os.stat(PICKLE_PATH)
    summary_lines.append(f"Size: {st.st_size} bytes")
except Exception as e:
    summary_lines.append(f"Could not stat file: {e}")

# Disassemble pickle
try:
    with open(PICKLE_PATH, 'rb') as f:
        data = f.read()
    summary_lines.append('\n=== pickletools.dis ===')
    # Limit disassembly length to avoid huge output
    dis = pickletools.dis(data, out=open(os.devnull, 'w'))
    # pickletools.dis prints to file; instead use genops to get tokens
    ops = list(pickletools.genops(data))
    summary_lines.append(f"Found {len(ops)} pickle ops (showing first 50):")
    for i, op in enumerate(ops[:50]):
        summary_lines.append(f"{i+1:03}: {op}")
except Exception as e:
    summary_lines.append(f"Disassembly failed: {e}")

# Attempt joblib.load first (some sklearn models saved with joblib)
loaded_obj = None
load_error = None
try:
    try:
        loaded_obj = joblib.load(PICKLE_PATH)
        summary_lines.append('\n=== Loaded with joblib.load ===')
        summary_lines.append(f"Type: {type(loaded_obj)}")
    except Exception as je:
        summary_lines.append('\njoblib.load failed, trying pickle.load')
        try:
            with open(PICKLE_PATH, 'rb') as f:
                loaded_obj = pickle.load(f)
            summary_lines.append('\n=== Loaded with pickle.load ===')
            summary_lines.append(f"Type: {type(loaded_obj)}")
        except Exception as pe:
            load_error = pe
            summary_lines.append(f"pickle.load failed: {pe}")
except Exception as e:
    load_error = e
    summary_lines.append(f"Loading attempt raised: {e}")

# If loaded, try to summarize common model attributes
if loaded_obj is not None:
    try:
        summary_lines.append('\n=== Object summary ===')
        # If estimator-like
        attrs = ['__class__', 'get_params', 'classes_', 'coef_', 'intercept_', 'feature_names_in_', 'n_features_in_']
        for a in attrs:
            try:
                val = getattr(loaded_obj, a)
                summary_lines.append(f"{a}: {type(val)}")
            except Exception:
                summary_lines.append(f"{a}: <not present or inaccessible>")
        # If sklearn pipeline or dict
        if hasattr(loaded_obj, 'named_steps'):
            summary_lines.append('named_steps: ' + ','.join(loaded_obj.named_steps.keys()))
        if isinstance(loaded_obj, dict):
            summary_lines.append(f"dict keys: {list(loaded_obj.keys())[:20]}")
        # If pandas DataFrame
        try:
            import pandas as pd
            if isinstance(loaded_obj, pd.DataFrame):
                summary_lines.append(f"DataFrame shape: {loaded_obj.shape}")
                summary_lines.append(f"DataFrame columns: {list(loaded_obj.columns)[:20]}")
        except Exception:
            pass
    except Exception as e:
        summary_lines.append(f"Error summarizing object: {e}")

# Save summary
try:
    with open(OUT_SUMMARY, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines))
    print(f"Wrote summary to: {OUT_SUMMARY}")
except Exception as e:
    print(f"Failed to write summary: {e}")

# Also print to stdout (limit)
print('\n'.join(summary_lines[:200]))
if load_error:
    print('\nLoad error:', load_error)

print('\nDone')
