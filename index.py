python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import numpy as np

# Load the datasets
traffic_data = pd.read_csv('Urban_Transportation_and_Traffic_Congestion_Data.csv')
air_quality_data = pd.read_csv('Air_Quality_Data.csv')

# Preprocess data (example: filter for a specific region or time period)
traffic_data = traffic_data[traffic_data['City'] == 'Abu Dhabi']
air_quality_data = air_quality_data[air_quality_data['City'] == 'Abu Dhabi']

# Merge datasets on common columns like date and region
traffic_air_quality = pd.merge(traffic_data, air_quality_data, on=['Date', 'Region'])

# Perform exploratory data analysis
plt.figure(figsize=(10, 6))
sns.lineplot(data=traffic_air_quality, x='Date', y='Traffic_Flow', label='Traffic Flow')
sns.lineplot(data=traffic_air_quality, x='Date', y='PM2.5', label='PM2.5 Levels')
plt.title('Traffic Flow vs Air Quality Over Time')
plt.xlabel('Date')
plt.ylabel('Metrics')
plt.legend()
plt.show()

# Predictive Modeling: Predict PM2.5 levels based on traffic flow
X = traffic_air_quality['Traffic_Flow'].values.reshape(-1, 1)
y = traffic_air_quality['PM2.5'].values

# Train a simple linear regression model
model = LinearRegression()
model.fit(X, y)

# Make predictions
traffic_air_quality['Predicted_PM2.5'] = model.predict(X)

# Visualize predictions
plt.figure(figsize=(10, 6))
sns.scatterplot(data=traffic_air_quality, x='Traffic_Flow', y='PM2.5', label='Actual PM2.5')
sns.lineplot(data=traffic_air_quality, x='Traffic_Flow', y='Predicted_PM2.5', color='red', label='Predicted PM2.5')
plt.title('Traffic Flow vs Predicted PM2.5 Levels')
plt.xlabel('Traffic Flow')
plt.ylabel('PM2.5 Levels')
plt.legend()
plt.show()

# Save the enriched dataset
traffic_air_quality.to_csv('Enriched_Traffic_AirQuality_Data.csv', index=False)
