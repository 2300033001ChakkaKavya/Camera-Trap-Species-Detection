
import pandas as pd

base = r"reports\model_evaluation"

files = {
    "CIS": base + r"\balanced_cis_confusion_matrix.csv",
    "TRANS": base + r"\balanced_trans_confusion_matrix.csv"
}

for split, path in files.items():
    cm = pd.read_csv(path, index_col=0)
    cm = cm.apply(pd.to_numeric, errors="coerce").fillna(0)

    errors = []

    for actual in cm.index:
        for predicted in cm.columns:
            if actual != predicted:
                count = int(cm.loc[actual, predicted])
                if count > 0:
                    errors.append((actual, predicted, count))

    errors.sort(key=lambda x: x[2], reverse=True)

    print(f"\n===== {split}: TOP 10 ERRORS =====")

    for actual, predicted, count in errors[:10]:
        print(f"{actual} -> {predicted}: {count}")
