import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def tanh(x):
    return np.tanh(x)


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = relu(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2)
        return self.A2

    def compute_loss(self, y, A2):
        m = y.shape[0]
        loss = -1 / m * np.sum(
            y * np.log(A2 + 1e-8) +
            (1 - y) * np.log(1 - A2 + 1e-8)
        )
        return loss

    def backward(self, X, y):
        m = X.shape[0]
        dZ2 = self.A2 - y
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * (self.Z1 > 0)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)
        self.W2 -= 0.01 * dW2
        self.b2 -= 0.01 * db2
        self.W1 -= 0.01 * dW1
        self.b1 -= 0.01 * db1

    def train(self, X, y, epochs):
        for epoch in range(epochs):
            A2 = self.forward(X)
            loss = self.compute_loss(y, A2)
            self.backward(X, y)
            if (epoch + 1) % 100 == 0:
                print(f'Epoch {epoch + 1}/{epochs}, Loss: {loss:.4f}')

    def predict(self, X):                         
        A2 = self.forward(X)
        return (A2 > 0.5).astype(int)

    def visualize_decision_boundary(self, X, y):  
        x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
        y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 100),
            np.linspace(y_min, y_max, 100)
        )
        Z = self.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        plt.contourf(xx, yy, Z, alpha=0.8)
        plt.scatter(X[:, 0], X[:, 1], c=y.flatten(), edgecolors='k', marker='o')
        plt.title("Decision Boundary")
        plt.show()


if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.rand(100, 2)
    y = (X[:, 0] + X[:, 1] > 1).astype(int).reshape(-1, 1)

    nn = NeuralNetwork(input_size=2, hidden_size=5, output_size=1)
    nn.train(X, y, epochs=1000)

    predictions = nn.predict(X)
    print("Predictions:\n", predictions[:10])

    nn.visualize_decision_boundary(X, y)           