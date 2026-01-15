import numpy as np

class BinaryPerceptron:
    def __init__(self, lr=0.1, epochs=50, random_state=16):
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state

        # Empty weights start
        self.w = None
        self.b = 0.0
        self.loss_history_ = []

    def _init_params(self, n_features):
        rng = np.random.default_rng(self.random_state)
        self.w = rng.normal(loc=0.0, scale=0.01, size=(n_features,))
        self.b = 0.0

    def _linear(self, X):
        return X @ self.w + self.b

    def _predict_raw(self, X):
        return self._linear(X)

    def predict(self, X):
        scores = self._predict_raw(X)
        return (scores >= 0).astype(int)

    def fit(self, X, y ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        N, D = X.shape
        self._init_params(D)

        for epoch in range(1, self.epochs + 1):
            preds = self.predict(X)
            errors = y - preds
            self.w += self.lr * (X.T @ errors)
            self.b += self.lr * errors.sum()

            mistakes = np.count_nonzero(errors)
            self.loss_history_.append(mistakes)


        return self


class SLP_OVR:
    def __init__(self, lr=0.1, epochs=50, random_state=16):
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state
        self.classes_ = None
        self.models_ = []  #Binary Perceptron for every unuqiue y

    def fit(self, X, y ):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = []

        for cls_idx, cls in enumerate(self.classes_):
            y_bin = (y == cls).astype(int)
            bp = BinaryPerceptron(
                lr=self.lr,
                epochs=self.epochs,
                random_state=self.random_state + cls_idx  #Different seed for every BP because we want different start weights for every BP.
            )
            bp.fit(X, y_bin)
            self.models_.append(bp)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        scores = []
        for bp in self.models_:
            scores.append(bp._predict_raw(X))
        return np.vstack(scores).T

    def predict(self, X):
        scores = self.decision_function(X)
        idx = np.argmax(scores, axis=1)
        return self.classes_[idx]


class MLPFromScratch:
    def __init__(self, input_dim, hidden_dim, output_dim, lr=0.01, epochs=200):
        np.random.seed(16)
        self.lr = lr
        self.epochs = epochs

        # Weights and biases
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * 0.1
        self.b2 = np.zeros((1, output_dim))

    # ReLU activation
    def _activation(self, Z):
        return np.maximum(0, Z)

    def _activation_derivative(self, A):
        return (A > 0).astype(float)

    # Softmax output layer
    def _softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return expZ / np.sum(expZ, axis=1, keepdims=True)

    # Forward pass
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self._activation(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self._softmax(self.Z2)
        return self.A2

    # Backpropagation (SGD)
    def backward(self, X, y_true):
        m = X.shape[0]

        dZ2 = self.A2 - y_true
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self._activation_derivative(self.A1)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

        # SGD update
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    # Training
    def fit(self, X, y_true):
        losses = []
        for epoch in range(1, self.epochs + 1):
            y_pred = self.forward(X)
            loss = -np.mean(np.sum(y_true * np.log(y_pred + 1e-8), axis=1))
            losses.append(loss)
            self.backward(X, y_true)

        self.loss_history_ = losses

    # Prediction
    def predict(self, X):
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)
