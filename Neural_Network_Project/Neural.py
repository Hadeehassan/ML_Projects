from PIL import Image
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import os

# -------- ACTIVATIONS ----------
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def sigmoid(x):
    x = np.clip(x, -500, 500)  # prevent overflow
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

# -------- FEED FORWARD ----------
def feed_forward(X, weights, activations):
    layer_values = {"Z": [], "A": [X.T]}  # Store Z and A for backprop

    for i in range(len(weights)):
        W = weights[i]
        A_prev = layer_values["A"][-1]

        Z = np.dot(W, A_prev)
        layer_values["Z"].append(Z)

        # Hidden layers
        if i < len(weights)-1:
            if activations[i] == "relu":
                A = relu(Z)
            else:
                A = sigmoid(Z)
        else:  # Output layer always sigmoid
            A = sigmoid(Z)

        layer_values["A"].append(A)

    return layer_values["A"][-1], layer_values

# -------- BACKPROPAGATION ----------
def back_propagation(layer_values, weights, Y, activations, learning_rate):
    L = len(weights)
    deltas = [None] * L

    # Output layer delta
    O_L = layer_values["A"][-1]
    delta_L = (Y - O_L) * O_L * (1 - O_L)
    deltas[-1] = delta_L

    # Hidden layers
    for l in reversed(range(L-1)):
        Z_l = layer_values["Z"][l]
        W_next = weights[l+1]
        delta_next = deltas[l+1]

        sum_term = np.dot(W_next.T, delta_next)

        if activations[l] == "relu":
            delta_l = relu_derivative(Z_l) * sum_term
        else:
            A_l = layer_values["A"][l+1]
            delta_l = A_l * (1 - A_l) * sum_term

        deltas[l] = delta_l

    # Update weights
    for l in range(L):
        O_prev = layer_values["A"][l]
        weights[l] += learning_rate * np.outer(deltas[l], O_prev)

    return weights

# -------- INITIALIZE WEIGHTS ----------
def initialize_parameters(layer_sizes):
    weights = []
    for i in range(1, len(layer_sizes)):
        W = np.random.randn(layer_sizes[i], layer_sizes[i-1]) * 0.01
        weights.append(W)
    return weights

# -------- PREDICTION ----------
def predict(X, weights, activations):
    if X.ndim == 1:
        X = X.reshape(1, -1)

    preds = []
    for sample in X:
        out, _ = feed_forward(sample, weights, activations)
        preds.append(1 if out >= 0.5 else 0)

    return np.array(preds)

# -------- LOAD DATA ----------
df = pd.read_csv(r"D:\ML_As\cat_dog.csv")
df = df.sample(n=5000, random_state=42).reset_index(drop=True)
image_folder = r"D:\ML_As\cat_dog"

X = []
Y = []

for _, row in df.iterrows():
    img_name = row["image"]
    img_label = row["labels"]

    img = Image.open(os.path.join(image_folder, img_name)).convert("RGB")
    img = img.resize((32,32))
    img_array = np.array(img)/255.0
    img_flat = img_array.flatten()

    X.append(img_flat)
    Y.append(img_label)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.int32)

# Split data
X_train, X_temp, Y_train, Y_temp = train_test_split(X, Y, test_size=0.3, random_state=42)
X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)

# -------- NETWORK CONFIG ----------
NumOfLayer = int(input("Enter number of hidden layers: "))
neurons = []
activations_list = []

for i in range(NumOfLayer):
    n = int(input(f"Enter number of neurons for hidden layer {i+1}: "))
    neurons.append(n)
    
    act = input(f"Enter activation for hidden layer {i+1} (relu/sigmoid): ").lower()
    while act not in ["relu", "sigmoid"]:
        act = input("Invalid activation! Choose relu or sigmoid: ").lower()
    activations_list.append(act)
    
layer_sizes = [X_train.shape[1]] + neurons + [1]

# -------- TRAINING LOOP ----------
learning_rate = 0.01
epochs = 50

for epoch in range(epochs):
    # Shuffle training data
    indices = np.arange(X_train.shape[0])
    np.random.shuffle(indices)
    X_train_shuffled = X_train[indices]
    Y_train_shuffled = Y_train[indices]

    total_loss = 0
    for x_sample, y_sample in zip(X_train_shuffled, Y_train_shuffled):
        out, layer_values = feed_forward(x_sample, weights, activations_list)
        weights = back_propagation(layer_values, weights, y_sample, activations_list, learning_rate)

        # Binary cross-entropy loss
        out_clipped = np.clip(out, 1e-7, 1-1e-7)
        total_loss += -(y_sample * np.log(out_clipped) + (1 - y_sample) * np.log(1 - out_clipped))

    avg_loss = total_loss / X_train.shape[0]

    # Validation accuracy
    val_preds = predict(X_val, weights, activations_list)
    val_acc = np.mean(val_preds == Y_val)

    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.4f}")

# -------- TEST ----------
test_preds = predict(X_test, weights, activations_list)
test_acc = np.mean(test_preds == Y_test)
print(f"Test Accuracy: {test_acc:.4f}")
