import numpy as np

# activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


class ANN:

    def __init__(self, input_size, hidden_size, output_size):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # weights and biases
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    # forward propagation
    def forward(self, X):

        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = sigmoid(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = sigmoid(self.Z2)

        return self.A2

    # binary cross entropy loss
    def compute_loss(self, y, A2):

        m = y.shape[0]

        loss = -1 / m * np.sum(
            y * np.log(A2 + 1e-8) +
            (1 - y) * np.log(1 - A2 + 1e-8)
        )

        return loss

    # backward propagation
    def backward(self, X, y):

        m = X.shape[0]

        # output layer gradients
        dZ2 = self.A2 - y
        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

        # hidden layer gradients
        dZ1 = np.dot(dZ2, self.W2.T) * sigmoid_derivative(self.Z1)
        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

        return dW1, db1, dW2, db2

    # update parameters
    def update_parameters(self, dW1, db1, dW2, db2, learning_rate):

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

    # training loop
    def train(self, X, y, learning_rate, num_iterations):

        for i in range(num_iterations):

            # forward
            A2 = self.forward(X)

            # loss
            loss = self.compute_loss(y, A2)

            # backward
            dW1, db1, dW2, db2 = self.backward(X, y)

            # update
            self.update_parameters(
                dW1, db1, dW2, db2, learning_rate
            )

            if i % 100 == 0:
                print(f"Iteration {i}, Loss: {loss}")


# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# model
ann = ANN(
    input_size=2,
    hidden_size=4,
    output_size=1
)

# train
ann.train(
    X,
    y,
    learning_rate=0.1,
    num_iterations=10000
)

# predictions
output = ann.forward(X)

print("\nPredictions:")
print(output)

print("\nRounded Predictions:")
print(np.round(output))


def visualize_decision_boundary(model, X, y):

    import matplotlib.pyplot as plt

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.01),
        np.arange(y_min, y_max, 0.01)
    )

    Z = model.forward(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, levels=50, cmap='RdBu', alpha=0.6)
    plt.scatter(X[:, 0], X[:, 1], c=y.flatten(), edgecolors='k', marker='o')
    plt.title("Decision Boundary")
    plt.xlabel("Input 1")
    plt.ylabel("Input 2")
    plt.show()
    
    
visualize_decision_boundary(ann, X, y)