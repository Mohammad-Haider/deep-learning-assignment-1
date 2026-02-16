import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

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

X_train = train_data.drop(columns=['price_class'])
y_train = train_data['price_class']
X_test = test_data.drop(columns=['price_class'])
y_test = test_data['price_class']

X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32, requires_grad=True)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

input_size = X_train.shape[1]
hidden_size = 64
output_size = len(np.unique(y_train))
model = MLP(input_size, hidden_size, output_size)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 200
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_tensor)
    
    loss = loss_fn(outputs, y_train_tensor)
    
    loss.backward()
    optimizer.step()
    
    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

model.eval()


gradients_layer1 = np.zeros(X_train.shape[1])
gradients_layer2 = np.zeros(X_train.shape[1])

for i in range(X_train_tensor.shape[0]):
    optimizer.zero_grad()
    
    input_sample = X_train_tensor[i:i+1]
    
    input_sample = input_sample.clone().detach().requires_grad_(True)
    
    output = model(input_sample)
    
    loss = loss_fn(output, y_train_tensor[i:i+1])
    
    loss.backward()
    
    input_gradients = input_sample.grad.abs().cpu().numpy()
    
    gradients_layer1 += input_gradients.flatten()

grad_magnitude_layer1 = gradients_layer1 / X_train_tensor.shape[0]

plt.figure(figsize=(10, 5))

plt.bar(range(len(grad_magnitude_layer1)), grad_magnitude_layer1)
plt.title('Gradient Magnitudes for Input Features')
plt.xlabel('Feature Index')
plt.ylabel('Magnitude')

plt.tight_layout()
plt.show()
