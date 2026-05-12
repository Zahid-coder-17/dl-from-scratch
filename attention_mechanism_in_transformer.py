import numpy as np
np.random.seed(42)

seq_len = 4
d_model = 6
d_k = 8

X = np.random.rand(seq_len,d_model)

W_q = np.random.rand(d_model,d_k)
W_k = np.random.rand(d_model,d_k)
W_v = np.random.rand(d_model,d_k)

Q = X @ W_q
K = X @ W_k
V = X @ W_v

scores = Q @ K.T / np.sqrt(d_k)

def softmax(X):
    exp_x = np.exp(X - np.max(X,axis=1,keepdims=True))
    return exp_x/np.sum(exp_x,axis=1,keepdims=True)

attention_scores = softmax(scores)

output = attention_scores @ V


import matplotlib.pyplot as plt

plt.imshow(attention_scores,cmap='viridis')
plt.title("Attention Weights HeatMap")
plt.xlabel("Key position")
plt.ylabel("Query position")
plt.show()
