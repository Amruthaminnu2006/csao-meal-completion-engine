import pandas as pd
import numpy as np
from itertools import combinations


def precision_at_k(actual, predicted, k=5):
    predicted = predicted[:k]
    return len(set(predicted) & set(actual)) / k


def evaluate_cooccurrence():
    data = pd.read_csv("data/training_data.csv")

    # Build co-occurrence matrix
    cooccurrence = {}

    session_groups = data.groupby("session_id")

    for _, group in session_groups:
        items = group["item_id"].tolist()
        for item_a, item_b in combinations(items, 2):
            cooccurrence.setdefault(item_a, {})
            cooccurrence.setdefault(item_b, {})

            cooccurrence[item_a][item_b] = cooccurrence[item_a].get(item_b, 0) + 1
            cooccurrence[item_b][item_a] = cooccurrence[item_b].get(item_a, 0) + 1

    precisions = []

    for _, group in session_groups:
        actual_items = group["item_id"].tolist()

        # Take first item as seed (simulate partial cart)
        seed_item = actual_items[0]

        if seed_item in cooccurrence:
            sorted_items = sorted(
                cooccurrence[seed_item].items(),
                key=lambda x: x[1],
                reverse=True
            )
            predicted_items = [item[0] for item in sorted_items]
        else:
            predicted_items = []

        p = precision_at_k(actual_items, predicted_items, k=5)
        precisions.append(p)

    print("Co-occurrence Model Precision@5:", np.mean(precisions))


if __name__ == "__main__":
    evaluate_cooccurrence()