"""Pack code + data + tuning database for Kaggle: checkpoints/kaggle_upload.zip (must be run from the repo root)."""
import glob
import os
import sqlite3
import zipfile

files = [p for p in glob.glob('src/**', recursive=True) if os.path.isfile(p) and '__pycache__' not in p]
files += glob.glob('data/METR-LA/*') + ['requirements.txt', 'checkpoints/tuning/optuna.db']

# the database must not be in the middle of a write
# open it and check it is readable and consistent
con = sqlite3.connect('checkpoints/tuning/optuna.db')
assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
con.close()

with zipfile.ZipFile('checkpoints/kaggle_upload.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, 'topic4/' + p.replace(os.sep, '/'))
print(len(files), 'files,', round(os.path.getsize('checkpoints/kaggle_upload.zip') / 1e6), 'MB ->',
      os.path.abspath('checkpoints/kaggle_upload.zip'))
