import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

class FuzzyDecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.tree = None

    def fuzzy_membership(self, value, lower, upper):
        """
        Fuzzy membership function that returns a degree of membership
        between 0 and 1 for the value in the given range.
        """
        if value < lower:
            return 0
        elif value > upper:
            return 1
        else:
            return (value - lower) / (upper - lower)

    def build_tree(self, X, y, depth=0):
        """
        Recursively build the fuzzy decision tree.
        """
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # Stopping condition: maximum depth or pure node
        if depth == self.max_depth or n_classes == 1:
            return np.bincount(y).argmax()

        # Initialize best split variables
        best_gini = float("inf")
        best_split = None
        best_left = None
        best_right = None

        # Iterate over all features and values
        for feature in range(n_features):
            feature_values = np.unique(X[:, feature])

            for value in feature_values:
                left_mask = X[:, feature] <= value
                right_mask = ~left_mask
                left_y, right_y = y[left_mask], y[right_mask]

                # Fuzzy splits: Use fuzzy membership for more complex decision boundaries
                left_fuzzy = [self.fuzzy_membership(v, value - 0.5, value + 0.5) for v in left_y]
                right_fuzzy = [self.fuzzy_membership(v, value - 0.5, value + 0.5) for v in right_y]
                
                # Calculate the Gini score for the split
                gini_left = 1.0 - np.sum(np.array(left_fuzzy) ** 2)
                gini_right = 1.0 - np.sum(np.array(right_fuzzy) ** 2)
                weighted_gini = len(left_y) / n_samples * gini_left + len(right_y) / n_samples * gini_right

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_split = (feature, value)
                    best_left = (left_mask, left_y)
                    best_right = (right_mask, right_y)

        # Recursively build subtrees
        if best_split:
            left_tree = self.build_tree(X[best_left[0]], best_left[1], depth + 1)
            right_tree = self.build_tree(X[best_right[0]], best_right[1], depth + 1)
            return {"feature": best_split[0], "value": best_split[1], "left": left_tree, "right": right_tree}

        return np.bincount(y).argmax()  # Return the most frequent class in case of no split

    def fit(self, X, y):
        """
        Fit the fuzzy decision tree model.
        """
        self.tree = self.build_tree(X, y)

    def predict_sample(self, sample, tree):
        """
        Predict a single sample recursively using the decision tree.
        """
        if isinstance(tree, dict):
            feature = tree["feature"]
            value = tree["value"]
            if sample[feature] <= value:
                return self.predict_sample(sample, tree["left"])
            else:
                return self.predict_sample(sample, tree["right"])
        return tree

    def predict(self, X):
        """
        Predict a set of samples.
        """
        return [self.predict_sample(sample, self.tree) for sample in X]

# Load data (npy format)

X = np.load("/root/table_transformer/dataset/iscxvpn2016/npy/flows_X.npy")      # [N, T, F]
y = np.load("/root/table_transformer/dataset/iscxvpn2016/npy/flows_y.npy")      # [N]

# Flatten the data for decision tree input
N, T, F = X.shape
X = X.reshape(N, T * F)   # [N, T*F]
# Split into train and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# Initialize and train the fuzzy decision tree
fuzzy_tree = FuzzyDecisionTree(max_depth=3)

fuzzy_tree.fit(X_train, y_train)

# Predict and evaluate accuracy
y_pred = fuzzy_tree.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

