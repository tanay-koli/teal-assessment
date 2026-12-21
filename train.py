"""Fit the selected final model on all training data and save model.joblib."""
from pathlib import Path

import joblib

from eval_utils import load_data
from features import build_svc_e2

FINAL_MODEL_NAME = 'E2 union + head40 + LinearSVC'


def build_final():
    return build_svc_e2(C=0.5)


def main():
    df = load_data()
    model = build_final().fit(df.clean, df.categories)
    model_path = Path(__file__).with_name('model.joblib')
    joblib.dump(model, model_path)
    print(f'fitted {FINAL_MODEL_NAME} on {len(df)} rows -> {model_path.name}')


if __name__ == '__main__':
    main()
