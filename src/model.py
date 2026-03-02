import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("data/training_data.csv")

features = [
    "price",
    "popularity",
    "price_sensitivity",
    "avg_order_value",
    "order_frequency",
    "cart_size"
]

X = data[features].values
y = data["label"].values
session_ids = data["session_id"].values

# Normalize
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test, session_train, session_test = train_test_split(
    X, y, session_ids, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# Model
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(len(features), 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x


model = SimpleModel()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 5

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

print("Training completed!")

# -----------------------------
# Precision@5 Evaluation
# -----------------------------

model.eval()
with torch.no_grad():
    test_scores = model(X_test).numpy().flatten()

test_df = pd.DataFrame({
    "session_id": session_test,
    "label": y_test.numpy().flatten(),
    "score": test_scores
})

def precision_at_k(actual, predicted, k=5):
    predicted = predicted[:k]
    return len(set(predicted) & set(actual)) / k

precisions = []

for session_id, group in test_df.groupby("session_id"):
    group = group.sort_values("score", ascending=False)
    top_k = group.head(5)

    predicted_indices = top_k.index.tolist()
    actual_indices = group[group["label"] == 1].index.tolist()

    if len(actual_indices) == 0:
        continue

    p = precision_at_k(actual_indices, predicted_indices, k=5)
    precisions.append(p)

print("Neural Model Precision@5:", np.mean(precisions))