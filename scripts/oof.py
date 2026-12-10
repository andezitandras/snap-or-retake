import sys
from pathlib import Path
import pandas as pd
import numpy as np

# 01: Takes one folder: models/<name>, and optionally --pattern '<glob>'
#     (default *_val.csv; *_val_tta1.csv picks the single-view predictions of a
#     run whose config has predict.tta > 1)
folder = Path(sys.argv[1])
pattern = sys.argv[sys.argv.index('--pattern') + 1] if '--pattern' in sys.argv else '*_val.csv'

# 02: Finds its four files
files = sorted(folder.glob(pattern))
if len(files) != 4:
    raise ValueError(f"Error: Found {len(files)} files, expected exactly 4.")

dfs = []
for f in files:
    df = pd.read_csv(f)
    # 03: Keeps the rows with eval_ok == 1
    valid = df[df['eval_ok'] == 1]
    
    # 04: Prints the RMSE of each file
    rmse = np.sqrt(((valid['pred'] - valid['usability']) ** 2).mean())
    print(f"..._{f.name.split('_', 1)[-1]}: RMSE {rmse:.4f} on {len(valid)}")
    dfs.append(valid)

# HOW TO POOL: Stack the rows of the four files into one table
pooled = pd.concat(dfs)

# Calculate one RMSE over all the rows
oof_rmse = np.sqrt(((pooled['pred'] - pooled['usability']) ** 2).mean())
print(f"out-of-fold RMSE {oof_rmse:.4f} on {len(pooled)} photographs")