import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import datasets

# -----------------------------
# Load breast cancer dataset
# -----------------------------
bc = datasets.load_breast_cancer()
X, y = bc.data, bc.target  # X has 30 features

# -----------------------------
# Logistic Regression from scratch
# -----------------------------
class LogisticRegression:
    def __init__(self, lr=0.001, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            z = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(z)

            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X):
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)

    def predict(self, X):
        return np.where(self.predict_proba(X) >= 0.5, 1, 0)

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=123
)

# -----------------------------
# Train model
# -----------------------------
clf = LogisticRegression(lr=0.01, n_iters=1000)
clf.fit(X_train, y_train)

# -----------------------------
# Inference
# -----------------------------
prediction = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)

# -----------------------------
# Accuracy
# -----------------------------
accuracy = np.mean(prediction == y_test)
print("Accuracy =", accuracy)

# Print first 5 test predictions with probabilities
print("\nFirst 5 predictions (class / probability / true label):")
for i in range(5):
    print(f"Pred: {prediction[i]}, Prob: {y_prob[i]:.4f}, True: {y_test[i]}")

# -----------------------------
# Plotting (Pick 2 features for visualization)
# -----------------------------
feature1 = 0  # mean radius
feature2 = 1  # mean texture

plt.figure(figsize=(8, 6))
cmap = plt.get_cmap("viridis")

# Scatter plot of train and test data using two features
plt.scatter(X_train[:, feature1], X_train[:, feature2], c=y_train, cmap=cmap, s=25, label="Train data")
plt.scatter(X_test[:, feature1], X_test[:, feature2], c=y_test, cmap=cmap, s=40, marker="x", label="Test data")

plt.title("Breast Cancer Logistic Regression (2 Feature Scatter)")
plt.xlabel(f"Feature {feature1}: {bc.feature_names[feature1]}")
plt.ylabel(f"Feature {feature2}: {bc.feature_names[feature2]}")
plt.legend()
plt.show()
