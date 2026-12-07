import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

df = pd.DataFrame({
    "speed":    [2, 3, 4, 5, 6, 7, 8],
    "strength": [3, 4, 5, 6, 5, 5, 5],
    "level": ["Beginner", "Beginner", "Beginner", "Beginner",
              "Advanced", "Advanced", "Beginner"]
})
new_player = pd.DataFrame({"speed": [9], "strength": [5]})

X = df[["speed", "strength"]]
y = df["level"]

model_k1 = KNeighborsClassifier(n_neighbors=1)
model_k1.fit(X, y)
print(f"K = 1: {model_k1.predict(new_player)[0]}")

model_k5 = KNeighborsClassifier(n_neighbors=5)
model_k5.fit(X, y)
print(f"K = 5: {model_k5.predict(new_player)[0]}")

# With K=1 only the closest point (8,5)-Beginner decides.
# With K=5 the five nearest are (8,5)-Beginner, (7,5)-Advanced, (6,5)-Advanced, (5,6)-Beginner, (4,5)-Beginner,
# so the majority vote flips the prediction to Advanced.
