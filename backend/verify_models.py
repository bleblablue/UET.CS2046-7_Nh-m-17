"""Check that all 11 saved model configurations load and predict."""

from __future__ import annotations

import pandas as pd

from app.predictor import FEATURE_COLUMNS, Predictor
from training.common import DATA_DIR


def main() -> None:
    predictor = Predictor()
    predictor.load_all()

    print("\nMODEL STATUS")
    for row in predictor.model_status():
        print(f"{'READY' if row['available'] else 'MISSING':8} {row['id']}: {row['reason'] or 'OK'}")

    test_path = DATA_DIR / "test.csv"
    test_df = pd.read_csv(test_path)
    row = test_df.loc[0, FEATURE_COLUMNS].astype(float).to_dict()

    result = predictor.predict("all", row)
    print("\nPREDICTIONS")
    for item in result["results"]:
        print(item)

    if result["success_count"] != 11:
        raise SystemExit(
            f"Chỉ {result['success_count']}/11 model chạy được. "
            "Kiểm tra artifact và phiên bản thư viện."
        )

    print("\nOK: all 11 models loaded and returned predictions.")


if __name__ == "__main__":
    main()
