import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CLASSES = {'commercial unit', 'flat', 'houseorplot', 'landparcel', 'others'}


def _run_cli(tmp_path, rows):
    inp = tmp_path / 'input.csv'
    out = tmp_path / 'out.csv'
    pd.DataFrame({'id': range(len(rows)), 'property_address': rows}).to_csv(inp, index=False)
    proc = subprocess.run(
        [sys.executable, str(tmp_path / 'predict.py'), str(inp), str(out)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    return proc, out


def test_predict_runs_from_other_folder(tmp_path):
    for name in ('predict.py', 'preprocess.py', 'model.joblib'):
        shutil.copy(REPO / name, tmp_path / name)

    proc, out = _run_cli(tmp_path, ['Flat-702, Floor 7, Thane', '  ', 'Café 5'])

    assert proc.returncode == 0, proc.stderr
    result = pd.read_csv(out)
    assert len(result) == 3
    assert result.predicted_category.iloc[0] in CLASSES
    assert pd.isna(result.predicted_category.iloc[1])
    assert result.predicted_category.iloc[2] in CLASSES
    assert '1 empty address row' in proc.stderr
    assert '1 distinct non-ASCII character' in proc.stderr


def test_predict_rejects_missing_column_and_bad_args(tmp_path):
    for name in ('predict.py', 'preprocess.py', 'model.joblib'):
        shutil.copy(REPO / name, tmp_path / name)
    bad = tmp_path / 'bad.csv'
    pd.DataFrame({'address': ['x']}).to_csv(bad, index=False)

    no_args = subprocess.run([sys.executable, str(tmp_path / 'predict.py')],
                             cwd=tmp_path, capture_output=True, text=True)
    bad_col = subprocess.run(
        [sys.executable, str(tmp_path / 'predict.py'), str(bad), str(tmp_path / 'out.csv')],
        cwd=tmp_path, capture_output=True, text=True,
    )

    assert no_args.returncode != 0 and 'usage' in no_args.stderr
    assert bad_col.returncode != 0 and 'property_address' in bad_col.stderr
