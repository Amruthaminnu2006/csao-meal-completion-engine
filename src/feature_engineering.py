import pandas as pd
import numpy as np

np.random.seed(42)

# Load datasets
items = pd.read_csv("data/items.csv")
users = pd.read_csv("data/users.csv")
sessions = pd.read_csv("data/sessions.csv")

# Merge
data = sessions.merge(items, on="item_id", how="left")
data = data.merge(users, on="user_id", how="left")

# Create cart size
cart_sizes = data.groupby("session_id")["item_id"].count().reset_index()
cart_sizes.columns = ["session_id", "cart_size"]
data = data.merge(cart_sizes, on="session_id", how="left")

# Encode categorical columns
data["category_encoded"] = data["category"].astype("category").cat.codes
data["cuisine_encoded"] = data["cuisine"].astype("category").cat.codes
data["persona_encoded"] = data["persona"].astype("category").cat.codes

# Positive samples
data["label"] = 1

# --------------------------
# Create Negative Samples
# --------------------------

all_item_ids = set(items["item_id"].unique())
negative_samples = []

session_groups = data.groupby("session_id")

for session_id, group in session_groups:
    user_id = group["user_id"].iloc[0]
    existing_items = set(group["item_id"].tolist())

    # Sample 2 negative items per session
    negative_items = list(all_item_ids - existing_items)
    sampled_negatives = np.random.choice(negative_items, 2, replace=False)

    for neg_item in sampled_negatives:
        item_info = items[items["item_id"] == neg_item].iloc[0]
        user_info = users[users["user_id"] == user_id].iloc[0]

        negative_samples.append({
            "session_id": session_id,
            "user_id": user_id,
            "restaurant_id": group["restaurant_id"].iloc[0],
            "item_id": neg_item,
            "timestamp": group["timestamp"].iloc[0],
            "category": item_info["category"],
            "cuisine": item_info["cuisine"],
            "price": item_info["price"],
            "popularity": item_info["popularity"],
            "persona": user_info["persona"],
            "preferred_cuisine": user_info["preferred_cuisine"],
            "price_sensitivity": user_info["price_sensitivity"],
            "avg_order_value": user_info["avg_order_value"],
            "order_frequency": user_info["order_frequency"],
            "cart_size": group["cart_size"].iloc[0],
            "category_encoded": -1,
            "cuisine_encoded": -1,
            "persona_encoded": -1,
            "label": 0
        })

neg_df = pd.DataFrame(negative_samples)

# Combine
final_data = pd.concat([data, neg_df], ignore_index=True)

final_data.to_csv("data/training_data.csv", index=False)

print("Training dataset with negatives created!")
print("Final shape:", final_data.shape)