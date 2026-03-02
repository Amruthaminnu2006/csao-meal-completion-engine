import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("data", exist_ok=True)

# -----------------------------
# 1️⃣ Generate Items
# -----------------------------

num_items = 2000

categories = ["Main", "Side", "Beverage", "Dessert"]
cuisines = [
    "North Indian", "South Indian", "Chinese",
    "Italian", "Mexican", "Biryani",
    "Fast Food", "Desserts"
]

items = []

for item_id in range(1, num_items + 1):
    category = np.random.choice(categories)
    cuisine = np.random.choice(cuisines)
    price = np.random.randint(80, 500)
    popularity = np.random.uniform(0, 1)

    items.append([
        item_id,
        category,
        cuisine,
        price,
        round(popularity, 3)
    ])

items_df = pd.DataFrame(items, columns=[
    "item_id", "category", "cuisine", "price", "popularity"
])

items_df.to_csv("data/items.csv", index=False)

print("Items dataset created!")


# -----------------------------
# 2️⃣ Generate Users
# -----------------------------

num_users = 10000
personas = ["Planner", "Explorer", "Habitual", "Budget", "Impulse"]

users = []

for user_id in range(1, num_users + 1):

    persona = np.random.choice(personas)
    preferred_cuisine = np.random.choice(cuisines)

    price_sensitivity = np.random.uniform(0.2, 1.0)
    avg_order_value = np.random.uniform(150, 600)
    order_frequency = np.random.randint(2, 20)

    users.append([
        user_id,
        persona,
        preferred_cuisine,
        round(price_sensitivity, 2),
        round(avg_order_value, 2),
        order_frequency
    ])

users_df = pd.DataFrame(users, columns=[
    "user_id",
    "persona",
    "preferred_cuisine",
    "price_sensitivity",
    "avg_order_value",
    "order_frequency"
])

users_df.to_csv("data/users.csv", index=False)

print("Users dataset created!")


# -----------------------------
# 3️⃣ Generate Sessions
# -----------------------------

num_sessions = 50000
sessions = []

for session_id in range(1, num_sessions + 1):

    user_id = np.random.randint(1, num_users + 1)
    restaurant_id = np.random.randint(1, 500)
    num_items_in_cart = np.random.randint(2, 6)

    for _ in range(num_items_in_cart):
        item_id = np.random.randint(1, num_items + 1)
        timestamp = np.random.randint(1, 180)

        sessions.append([
            session_id,
            user_id,
            restaurant_id,
            item_id,
            timestamp
        ])

sessions_df = pd.DataFrame(sessions, columns=[
    "session_id",
    "user_id",
    "restaurant_id",
    "item_id",
    "timestamp"
])

sessions_df.to_csv("data/sessions.csv", index=False)

print("Sessions dataset created!")
print("All datasets generated successfully!")