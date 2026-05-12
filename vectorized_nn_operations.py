import numpy as np
def vectorized_dot_product(a, b):  
    return np.dot(a, b)
def vectorized_matrix_multiplication(A, B):
    return np.dot(A, B)
def vectorized_activation_function(x, func=np.tanh):
    return func(x) 
def vectorized_loss_function(y_true, y_pred, func=np.mean_squared_error):
    return func(y_true, y_pred)
def vectorized_gradient_descent(X, y, weights, learning_rate=0.01):
    predictions = vectorized_dot_product(X, weights)
    errors = predictions - y
    gradient = vectorized_dot_product(X.T, errors) / len(y)
    weights -= learning_rate * gradient
    return weights

def vectorized_softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))  
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)
