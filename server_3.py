import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd

train_data = pd.read_csv('data/train.csv')
test_data = pd.read_csv('data/test.csv')

train_data.columns = train_data.columns.str.strip()
test_data.columns = test_data.columns.str.strip()

numeric_cols = train_data.select_dtypes(include=[np.number]).columns
non_numeric_cols = train_data.select_dtypes(exclude=[np.number]).columns

train_data[numeric_cols] = train_data[numeric_cols].fillna(train_data[numeric_cols].mean())
test_data[numeric_cols] = test_data[numeric_cols].fillna(test_data[numeric_cols].mean())

train_data[non_numeric_cols] = train_data[non_numeric_cols].fillna(train_data[non_numeric_cols].mode().iloc[0])
test_data[non_numeric_cols] = test_data[non_numeric_cols].fillna(test_data[non_numeric_cols].mode().iloc[0])

if 'price_class' in train_data.columns:
    X_train = train_data.drop(columns=['price_class'])
    y_train = train_data['price_class']
    X_test = test_data.drop(columns=['price_class'])
    y_test = test_data['price_class']
else:
    print("Column 'price class' not found in training data.")

X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

def cross_entropy_loss(y_pred, y_true):
    m = y_true.shape[0]
    loss = -1/m * np.sum(y_true * np.log(y_pred + 1e-8) + (1 - y_true) * np.log(1 - y_pred + 1e-8))
    return loss

y_train_one_hot = np.zeros((y_train.size, y_train.max() + 1))
y_train_one_hot[np.arange(y_train.size), y_train] = 1

y_test_one_hot = np.zeros((y_test.size, y_test.max() + 1))
y_test_one_hot[np.arange(y_test.size), y_test] = 1

input_size = X_train.shape[1]
hidden_size = 64
output_size = y_train_one_hot.shape[1]

def initialize_parameters():
    W1 = np.random.randn(input_size, hidden_size) * 0.01
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, hidden_size) * 0.01
    b2 = np.zeros((1, hidden_size))
    W3 = np.random.randn(hidden_size, output_size) * 0.01
    b3 = np.zeros((1, output_size))
    return W1, b1, W2, b2, W3, b3

def forward_propagation(X, W1, b1, W2, b2, W3, b3, activation_fn=sigmoid):
    Z1 = np.dot(X, W1) + b1
    A1 = activation_fn(Z1)
    
    Z2 = np.dot(A1, W2) + b2
    A2 = activation_fn(Z2)
    
    Z3 = np.dot(A2, W3) + b3
    A3 = sigmoid(Z3)
    return A1, A2, A3

def backward_propagation(X, Y, A1, A2, A3, W1, W2, W3, b1, b2, b3, activation_fn_derivative=sigmoid_derivative):
    m = X.shape[0]
    
    dZ3 = A3 - Y
    dW3 = np.dot(A2.T, dZ3) / m
    db3 = np.sum(dZ3, axis=0, keepdims=True) / m
    
    dZ2 = np.dot(dZ3, W3.T) * activation_fn_derivative(A2)
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m
    
    dZ1 = np.dot(dZ2, W2.T) * activation_fn_derivative(A1)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m
    
    return dW1, db1, dW2, db2, dW3, db3

def compute_gradient_magnitude(gradients):
    return np.linalg.norm(gradients)

def train_neural_network(X_train, y_train, X_val, y_val, activation_fn=sigmoid, activation_fn_derivative=sigmoid_derivative, learning_rate=0.01, epochs=200):
    W1, b1, W2, b2, W3, b3 = initialize_parameters()
    
    train_accuracies = []
    val_accuracies = []
    
    grad_magnitudes_layer1 = []
    grad_magnitudes_layer2 = []
    
    for epoch in range(epochs):
        A1, A2, A3 = forward_propagation(X_train, W1, b1, W2, b2, W3, b3, activation_fn)
        
        loss = cross_entropy_loss(A3, y_train)
        
        dW1, db1, dW2, db2, dW3, db3 = backward_propagation(X_train, y_train, A1, A2, A3, W1, W2, W3, b1, b2, b3, activation_fn_derivative)
        
        grad_magnitude_layer1 = compute_gradient_magnitude(dW1)
        grad_magnitude_layer2 = compute_gradient_magnitude(dW2)
        
        grad_magnitudes_layer1.append(grad_magnitude_layer1)
        grad_magnitudes_layer2.append(grad_magnitude_layer2)
        
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W3 -= learning_rate * dW3
        b3 -= learning_rate * db3
        
        train_accuracy = np.mean(np.argmax(A3, axis=1) == np.argmax(y_train, axis=1))
        train_accuracies.append(train_accuracy)
        
        A1_val, A2_val, A3_val = forward_propagation(X_val, W1, b1, W2, b2, W3, b3, activation_fn)
        val_accuracy = np.mean(np.argmax(A3_val, axis=1) == np.argmax(y_val, axis=1))
        val_accuracies.append(val_accuracy)
        
        if epoch % 50 == 0:
            print(f'Epoch {epoch}, Loss: {loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Validation Accuracy: {val_accuracy:.4f}')
    
    return W1, b1, W2, b2, W3, b3, train_accuracies, val_accuracies, grad_magnitudes_layer1, grad_magnitudes_layer2

X_train, X_val, y_train_one_hot, y_val = train_test_split(X_train, y_train_one_hot, test_size=0.2, random_state=42)

W1, b1, W2, b2, W3, b3, train_accuracies_sigmoid, val_accuracies_sigmoid, grad_magnitudes_layer1_sigmoid, grad_magnitudes_layer2_sigmoid = train_neural_network(
    X_train, y_train_one_hot, X_val, y_val, activation_fn=sigmoid, activation_fn_derivative=sigmoid_derivative)

W1, b1, W2, b2, W3, b3, train_accuracies_relu, val_accuracies_relu, grad_magnitudes_layer1_relu, grad_magnitudes_layer2_relu = train_neural_network(
    X_train, y_train_one_hot, X_val, y_val, activation_fn=relu, activation_fn_derivative=relu_derivative)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(grad_magnitudes_layer1_sigmoid, label='Layer 1 Gradient Magnitude (Sigmoid)')
plt.plot(grad_magnitudes_layer2_sigmoid, label='Layer 2 Gradient Magnitude (Sigmoid)')
plt.title('Gradient Magnitude with Sigmoid Activation')
plt.xlabel('Epochs')
plt.ylabel('Gradient Magnitude')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(grad_magnitudes_layer1_relu, label='Layer 1 Gradient Magnitude (ReLU)')
plt.plot(grad_magnitudes_layer2_relu, label='Layer 2 Gradient Magnitude (ReLU)')
plt.title('Gradient Magnitude with ReLU Activation')
plt.xlabel('Epochs')
plt.ylabel('Gradient Magnitude')
plt.legend()

plt.tight_layout()
plt.show()

