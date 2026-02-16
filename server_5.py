import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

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

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

input_size = X_train.shape[1]
hidden_size = 64
output_size = len(np.unique(y_train))

model = MLP(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def gradient_based_feature_attribution(model, X_test, y_test):
    model.eval()
    
    feature_importance = np.zeros(X_test.shape[1])
    
    for i in range(X_test.shape[0]):
        input_sample = torch.tensor(X_test[i:i+1], dtype=torch.float32, requires_grad=True)
        
        target = torch.tensor(y_test.iloc[i], dtype=torch.long).view(1)
        
        output = model(input_sample)
        
        loss = loss_fn(output, target)
        
        loss.backward()
        
        grad_magnitudes = input_sample.grad.abs().cpu().detach().numpy().flatten()
        
        feature_importance += grad_magnitudes
    
    ranked_features = np.argsort(feature_importance)[::-1]
    
    return ranked_features, feature_importance

ranked_features, feature_importance = gradient_based_feature_attribution(model, X_test, y_test)
print("Ranked Features:", ranked_features)

plt.bar(range(len(feature_importance)), feature_importance)
plt.title('Feature Importance Based on Gradient Magnitudes')
plt.xlabel('Feature Index')
plt.ylabel('Gradient Magnitude')
plt.show()
