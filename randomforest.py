import numpy as np
from collections import Counter
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as DecisionTree


class RandomForest:
    def __init__(
        self,
        n_trees=10,
        min_samples_split=2,
        max_depth=100,
        n_feats=None
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_feats = n_feats
        self.trees = []

    def _bootstrap_samples(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, n_samples, replace=True)
        return X[idxs], y[idxs]

    def fit(self, X, y):
        self.trees = []

        for _ in range(self.n_trees):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            X_sample, y_sample = self._bootstrap_samples(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)

        y_pred = []
        for preds in tree_preds:
            most_common = Counter(preds).most_common(1)[0][0]
            y_pred.append(most_common)

        return np.array(y_pred)


def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)


def main():
    # Load dataset
    data = datasets.load_breast_cancer()
    X, y = data.data, data.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest
    rf = RandomForest(
        n_trees=20,
        max_depth=10,
        n_feats=int(np.sqrt(X.shape[1]))
    )

    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    print("Accuracy:", accuracy(y_test, y_pred))


if __name__ == "__main__":
    main()
