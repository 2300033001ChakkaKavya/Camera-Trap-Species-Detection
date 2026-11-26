
import pandas as pd

file_path = r"reports\model_evaluation\balanced_trans_confusion_matrix.csv"

cm = pd.read_csv(file_path, index_col=0)
cm = cm.apply(pd.to_numeric, errors="coerce").fillna(0)

print("\nTop 15 misclassification pairs:\n")

errors = []

for actual in cm.index:
    for predicted in cm.columns:
        if actual != predicted:
            count = cm.loc[actual, predicted]
            if count > 0:
                errors.append((actual, predicted, int(count)))

errors.sort(key=lambda x: x[2], reverse=True)

for actual, predicted, count in errors[:15]:
    print(
        f"Actual: {actual:15} "
        f"Predicted: {predicted:15} "
        f"Errors: {count}"
    )
