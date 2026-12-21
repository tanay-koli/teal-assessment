"""Usage: python predict.py input.csv [output.csv]   (input needs a property_address column)"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from preprocess import clean_address, unhandled_non_ascii


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit('usage: python predict.py input.csv [output.csv]')
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) == 3 else Path('predictions.csv')
    df = pd.read_csv(in_path)
    if 'property_address' not in df.columns:
        sys.exit(f'error: {in_path} has no property_address column')

    addresses = df.property_address
    empty = addresses.isna() | (addresses.astype(str).str.strip() == '')
    addresses = addresses[~empty].astype(str)
    unknown = set()
    for s in addresses:
        unknown.update(unhandled_non_ascii(s))
    if unknown:
        print(f'warning: {len(unknown)} distinct non-ASCII character(s) unknown to the cleaner '
              'will be dropped', file=sys.stderr)
    model = joblib.load(Path(__file__).with_name('model.joblib'))
    preds = pd.Series(pd.NA, index=df.index, dtype=object)
    if len(addresses):
        preds.loc[~empty] = model.predict(addresses.map(clean_address))
    if empty.any():
        print(f'warning: {int(empty.sum())} empty address row(s) left unlabelled', file=sys.stderr)

    df['predicted_category'] = preds
    df.to_csv(out_path, index=False)


if __name__ == '__main__':
    main()
