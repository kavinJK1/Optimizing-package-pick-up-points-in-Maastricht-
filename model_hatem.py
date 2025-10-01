import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import seaborn as sns
import matplotlib.pyplot as plt

# Load the data from the two sheets
service_points = pd.read_excel("data.xlsx", sheet_name="Service Point Locations")
parcels_picked_up = pd.read_excel("data.xlsx", sheet_name="Service Point Parcels Picked Up")

# Reset the index to move row labels into a regular column
parcels_picked_up.reset_index(inplace=True)

# Rename the first column to 'day' and verify the renaming
parcels_picked_up.rename(columns={parcels_picked_up.columns[0]: 'day'}, inplace=True)

# Unpivot the parcels_picked_up data
parcels_picked_up = parcels_picked_up.melt(id_vars=['day'], var_name='Location ID', value_name='Parcels Picked Up')

# Merge the data on 'Location ID'
merged_data = pd.merge(parcels_picked_up, service_points, on='Location ID')


# Feature Engineering
merged_data['DayOfWeek'] = merged_data['day'] % 7
merged_data['Week'] = merged_data['day'] // 7
merged_data['Month'] = (merged_data['day'] // 30) % 12 + 1
merged_data['Season'] = merged_data['Month'] % 12 // 3 + 1

# Features and target variable
features = ['Population', 'X', 'Y', 'DayOfWeek', 'Week', 'Month', 'Season']
target = 'Parcels Picked Up'

X = merged_data[features]
y = merged_data[target]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f'Root Mean Squared Error: {rmse}')

# Visualize the correlation matrix of the features
plt.figure(figsize=(10, 8))
sns.heatmap(X.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Matrix of Features')
plt.show()

# Display the first few rows of the merged dataset
print(merged_data.head())

# Visualize the distribution of the target variable
plt.figure(figsize=(10, 6))
sns.histplot(merged_data['Parcels Picked Up'], bins=30, kde=True, color='blue', label='Actual')
sns.histplot(y_pred, bins=30, kde=True, color='red', label='Predicted')
plt.xlabel('Parcels Picked Up')
plt.ylabel('Frequency')
plt.title('Distribution of Actual vs Predicted Parcels Picked Up')
plt.legend()
plt.show()

# Visualize the relationship between a key feature and the target variable
plt.figure(figsize=(10, 6))
sns.scatterplot(x=merged_data['Population'], y=merged_data['Parcels Picked Up'])
plt.xlabel('Population')
plt.ylabel('Parcels Picked Up')
plt.title('Relationship between Population and Parcels Picked Up')
plt.show()

merged_data.to_excel("merged_data_model_trial.xlsx", index=False)
# Filter out days with 0 parcels picked up (service points closed)
non_zero_days = merged_data[merged_data['Parcels Picked Up'] != 0]

# Visual inspection: Boxplot of parcels picked up by day, season, month, and week
plt.figure(figsize=(16, 10))
sns.boxplot(x='DayOfWeek', y='Parcels Picked Up', data=non_zero_days)
plt.title('Parcels Picked Up by Day of Week')
plt.xlabel('Day of Week')
plt.ylabel('Parcels Picked Up')
plt.show()

plt.figure(figsize=(16, 10))
sns.boxplot(x='Season', y='Parcels Picked Up', data=non_zero_days)
plt.title('Parcels Picked Up by Season')
plt.xlabel('Season')
plt.ylabel('Parcels Picked Up')
plt.show()

plt.figure(figsize=(16, 10))
sns.boxplot(x='Month', y='Parcels Picked Up', data=non_zero_days)
plt.title('Parcels Picked Up by Month')
plt.xlabel('Month')
plt.ylabel('Parcels Picked Up')
plt.show()

plt.figure(figsize=(16, 10))
sns.boxplot(x='Week', y='Parcels Picked Up', data=non_zero_days)
plt.title('Parcels Picked Up by Week')
plt.xlabel('Week')
plt.ylabel('Parcels Picked Up')
plt.show()