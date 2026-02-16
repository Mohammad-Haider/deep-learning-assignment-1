import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

train_df = pd.read_csv('data/train.csv')

train_df.columns = train_df.columns.str.strip().str.replace(r'\s+', '', regex=True)

print([repr(col) for col in train_df.columns])

print("Dataset Structure:")
print(train_df.shape)
print(train_df.info())
print(train_df.columns)

print("\nMissing Values:")
missing_values = train_df.isnull().sum()
print(missing_values)

if 'minimum_nights' in train_df.columns:
    train_df['minimum_nights'].fillna(train_df['minimum_nights'].mean(), inplace=True)
else:
    print("Column 'minimum_nights' not found")

if 'room_type' in train_df.columns:
    train_df['room_type'].fillna(train_df['room_type'].mode()[0], inplace=True)
else:
    print("Column 'room_type' not found")

print("\nClass Distribution:")
target_counts = train_df['price_class'].value_counts()
print(target_counts)

target_counts.plot(kind='bar')
plt.title('Distribution of Price Class')
plt.xlabel('Price Class')
plt.ylabel('Number of Listings')
plt.show()

train_df = pd.get_dummies(train_df, columns=['neighbourhood_group', 'room_type'], drop_first=True)

numerical_features = ['minimum_nights', 'number_of_reviews', 'availability_365', 'amenity_score']
scaler = StandardScaler()
train_df[numerical_features] = scaler.fit_transform(train_df[numerical_features])

plt.figure(figsize=(10, 6))
sns.boxplot(x='price_class', y='amenity_score', data=train_df)
plt.title('Amenity Score vs Price Class')
plt.show()

corr_matrix = train_df[numerical_features].corr()
plt.figure(figsize=(10, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.show()

