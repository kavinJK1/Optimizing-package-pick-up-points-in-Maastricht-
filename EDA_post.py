import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# parse the excel file
def load_excel_sheets(filename):
    # Load the Excel file
    xls = pd.ExcelFile(filename)

    # Create a dictionary to store DataFrames for each sheet
    sheets_dict = {}

    # Loop through each sheet name
    for sheet_name in xls.sheet_names:
        # Load each sheet into a DataFrame
        sheets_dict[sheet_name] = pd.read_excel(xls, sheet_name=sheet_name)

    return sheets_dict


filename = "C:/Users/Adam/OneDrive/Pulpit/Period 5/eLab II/postAndL/data_Maastricht_2023.xlsx"
sheets_data = load_excel_sheets(filename)

clean_cbs = pd.read_excel("C:/Users/Adam/OneDrive/Pulpit/Period 5/eLab II/postAndL/cleaned_cbs_squares.xlsx")

nodes = sheets_data['Nodes']
edges = sheets_data['Edges']
CBS_Squares = sheets_data['CBS Squares']
service_point_locations = sheets_data['Service Point Locations']
home_deliveries = sheets_data['At-home Deliveries']
service_point_deliveries = sheets_data['Service Point Parcels Picked Up']

# Change to numeric
CBS_Squares['Population'] = pd.to_numeric(CBS_Squares['Population'], errors='coerce')


def cluster(df):
    df.columns = df.columns.astype(str)
    data = df.select_dtypes(include=[np.number])
    # K-means clustering
    # Specify the number of clusters
    k = 5
    # Create KMeans model
    kmeans = KMeans(n_clusters=k)
    # Fit the model to the data
    kmeans.fit(data)
    clusters = kmeans.labels_
    centroids = kmeans.cluster_centers_

    data['Cluster'] = clusters

    for i in range(k):
        cluster_data = data[data['Cluster'] == i]
        print(f"\nCluster {i} Statistics:")
        print(cluster_data.describe())

    centroids_df = pd.DataFrame(centroids)
    # print(centroids_df)
    return centroids_df


cluster(clean_cbs).to_excel('cbs_centroids.xlsx', index=False)
'''
Cluster 0:
Population: Very high
Age Distribution: Predominantly middle-aged (Age25-44 and Age45-64)
Household Types: High number of households, with a balance between single-person and multi-person households
Housing: High homeownership percentage, low rental and social housing percentage
Economic: Low percentage of low income households, moderate percentage of high income households
Location: Urban areas (high urbanization index), close to supermarkets
Cluster 1:
Population: Moderate
Age Distribution: Younger population (high Age0-14 and Age15-24)
Household Types: Lower number of households, more single-person households
Housing: Moderate homeownership, higher vacancy rates
Economic: Higher percentage of low income households
Location: Suburban, relatively further from supermarkets
Cluster 2:
Population: Low
Age Distribution: Older population (high Age45-64 and Age65+)
Household Types: Fewest households, predominantly multi-person households without kids
Housing: Lowest homeownership and highest rental percentages
Economic: Balanced income distribution
Location: Rural areas (low urbanization index), further from supermarkets
Cluster 3:
Population: High
Age Distribution: Broad age distribution with a focus on Age25-44
Household Types: High number of households, more two-parent households
Housing: High homeownership, low rental and social housing
Economic: High percentage of high income households, low low-income percentage
Location: Highly urbanized areas, close to supermarkets
Cluster 4:
Population: Very low
Age Distribution: Predominantly elderly (high Age65+)
Household Types: Very low number of households, highest single-person households
Housing: Moderate homeownership, highest vacant houses
Economic: Moderate to high percentage of low income households
Location: Very rural areas, distant from supermarkets
'''

cluster(service_point_locations).to_excel('service_centroids.xlsx', index=False)
'''
Cluster 0:
High Population and Activity: Very high population, the highest among the clusters, with correspondingly high delivery 
and pickup activity. This suggests a highly urbanized or densely populated area with significant commercial and residential activity.
Cluster 1:
Moderate to High Population and Activity: High population, with very high delivery and pickup rates. This cluster may 
represent commercial hubs or busy urban areas where both residential and business activities are substantial.
Cluster 2:
Low Population, Moderate Activity: Lower population but with disproportionately high pickup rates compared to 
deliveries. This could indicate areas specialized in distribution centers or logistics hubs that serve as collection 
points more than delivery destinations.
Cluster 3:
Very Low Population, Low Activity: The smallest population and lowest activity levels in both deliveries and pickups. 
This likely represents rural or sparsely populated areas with minimal commercial activity.
Cluster 4:
Moderate Population, High Deliveries: Population is moderate, but delivery numbers are very high, suggesting areas that 
might be major recipients of goods and services, possibly residential suburbs with less emphasis on pickups.
Cluster 5:
Moderate Population, Balanced Activity: Population is not as high as clusters 0 or 1 but has a balanced ratio of 
deliveries to pickups. This could indicate mixed-use areas where there is a good balance of residential and commercial 
activity.
'''

cluster(home_deliveries).to_excel('home_deliveries_centroids.xlsx', index=False)
'''Clusters 0 and 1 often show higher activity levels across various locations, suggesting these clusters might be 
handling more core or essential operations. 
Clusters 2 and 3 show moderate activities, possibly indicating 
specialized services or operations that are important but not as voluminous as those in Clusters 0 and 1. 
Cluster 4 consistently shows the lowest activity, which could indicate either specialized, infrequent operations or areas where 
strategic improvements could be targeted'''

cluster(service_point_deliveries).to_excel('service_point_centroids.xlsx', index=False)

assert home_deliveries.columns.equals(service_point_deliveries.columns), "Columns do not match between dataframes."
# Compute correlation between corresponding columns
correlations = {col: home_deliveries[col].corr(service_point_deliveries[col]) for col in home_deliveries.columns}

# Convert to DataFrame for plotting
corr_df = pd.DataFrame(list(correlations.items()), columns=['Column', 'Correlation'])

# Plotting
sns.barplot(data=corr_df, x='Column', y='Correlation')
plt.title('Correlation between Corresponding Columns of home deliveries and service point delivery')
plt.ylim(-1, 1)  # Correlation ranges from -1 to 1
plt.show()

# Correlation matrix service point locations
# Compute the correlation matrix for selected columns
correlation_matrix = service_point_locations[['Location ID', 'Total Deliveries', 'Total Pickups']].corr()

# Create a heatmap for the correlation matrix
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Correlation Matrix for Location ID, Total Deliveries, and Total Pickups')
plt.show()

# Calculate daily totals for both sheets
home_deliveries['Total Deliveries per Day'] = home_deliveries.drop('day\\location', axis=1).sum(axis=1)
service_point_deliveries['Total Pickups per Day'] = service_point_deliveries.drop('day\\location', axis=1).sum(axis=1)

# Create plots to visualize the daily totals
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 10), sharex=True)

# Plot for At-home Deliveries
axes[0].plot(home_deliveries['day\\location'], home_deliveries['Total Deliveries per Day'], label='Total Deliveries',
             color='blue')
axes[0].set_title('Daily Total At-home Deliveries')
axes[0].set_ylabel('Number of Deliveries')

# Plot for Service Point Parcels Pickups
axes[1].plot(service_point_deliveries['day\\location'], service_point_deliveries['Total Pickups per Day'], label='Total Pickups',
             color='green')
axes[1].set_title('Daily Total Service Point Parcels Picked Up')
axes[1].set_xlabel('Day of the Year')
axes[1].set_ylabel('Number of Pickups')

plt.tight_layout()
plt.show()

# Assuming the 'day\location' represents the day of the year 2023
date_index = pd.date_range(start='2023-01-01', periods=365, freq='D')

# Assign date index to both dataframes
home_deliveries['Date'] = date_index
service_point_deliveries['Date'] = date_index

# Extract day of the week and month
home_deliveries['Day of Week'] = home_deliveries['Date'].dt.day_name()
home_deliveries['Month'] = home_deliveries['Date'].dt.month_name()

service_point_deliveries['Day of Week'] = service_point_deliveries['Date'].dt.day_name()
service_point_deliveries['Month'] = service_point_deliveries['Date'].dt.month_name()

# Aggregate data by day of the week and month
weekly_deliveries = home_deliveries.groupby('Day of Week')['Total Deliveries per Day'].mean().reindex(
    ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
monthly_deliveries = home_deliveries.groupby('Month')['Total Deliveries per Day'].mean().reindex(
    ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
     'December'])

weekly_pickups = service_point_deliveries.groupby('Day of Week')['Total Pickups per Day'].mean().reindex(
    ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
monthly_pickups = service_point_deliveries.groupby('Month')['Total Pickups per Day'].mean().reindex(
    ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
     'December'])

# Plotting again with seaborn imported
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Weekly deliveries
sns.barplot(x=weekly_deliveries.index, y=weekly_deliveries.values, ax=axes[0, 0], palette="viridis")
axes[0, 0].set_title('Average Deliveries by Day of Week')
axes[0, 0].set_ylabel('Average Number of Deliveries')
axes[0, 0].set_xlabel('Day of the Week')

# Monthly deliveries
sns.barplot(x=monthly_deliveries.index, y=monthly_deliveries.values, ax=axes[0, 1], palette="viridis")
axes[0, 1].set_title('Average Deliveries by Month')
axes[0, 1].set_ylabel('Average Number of Deliveries')
axes[0, 1].set_xlabel('Month')

# Weekly pickups
sns.barplot(x=weekly_pickups.index, y=weekly_pickups.values, ax=axes[1, 0], palette="magma")
axes[1, 0].set_title('Average Pickups by Day of Week')
axes[1, 0].set_ylabel('Average Number of Pickups')
axes[1, 0].set_xlabel('Day of the Week')

# Monthly pickups
sns.barplot(x=monthly_pickups.index, y=monthly_pickups.values, ax=axes[1, 1], palette="magma")
axes[1, 1].set_title('Average Pickups by Month')
axes[1, 1].set_ylabel('Average Number of Pickups')
axes[1, 1].set_xlabel('Month')

plt.tight_layout()
plt.show()

# Another k-means clustering, this time on the combined data of deliveries and pickups:

# Prepare the data for clustering
# We'll combine the daily data from deliveries and pickups for each location into one dataframe
combined_data = pd.DataFrame({
    'Deliveries': home_deliveries.drop(['day\\location', 'Date', 'Day of Week', 'Month', 'Total Deliveries per Day'],
                                       axis=1).sum(),
    'Pickups': service_point_deliveries.drop(['day\\location', 'Date', 'Day of Week', 'Month', 'Total Pickups per Day'],
                                             axis=1).sum()
})

# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(combined_data)

# Finding the optimal number of clusters using the Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(scaled_data)
    wcss.append(kmeans.inertia_)

# Plot the WCSS to find the elbow
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# Applying K-means with the chosen number of clusters
kmeans = KMeans(n_clusters=3, init='k-means++', max_iter=300, n_init=10, random_state=42)
cluster_labels = kmeans.fit_predict(scaled_data)

# Assign the cluster labels back to the original data
combined_data['Cluster'] = cluster_labels

# Visualize the clusters
plt.figure(figsize=(10, 6))
sns.scatterplot(x=combined_data['Deliveries'], y=combined_data['Pickups'], hue=combined_data['Cluster'],
                palette='viridis', s=100, alpha=0.6)
plt.title('Cluster Visualization of Locations Based on Deliveries and Pickups')
plt.xlabel('Total Deliveries')
plt.ylabel('Total Pickups')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

# Show the characteristics of each cluster
cluster_summary = combined_data.groupby('Cluster').agg(['mean', 'std', 'min', 'max'])
# print(cluster_summary)


# Plotting customer locations.
plt.figure(figsize=(10, 6))
plt.scatter(nodes['X'], nodes['Y'], alpha=0.5)
plt.title('Scatter Plot of Nodes Coordinates')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.grid(True)
plt.show()

# Plotting 'X' and 'Y' coordinates for both "Service Point Locations" and "Nodes" on the same plot for comparison
plt.figure(figsize=(12, 8))
plt.scatter(nodes['X'], nodes['Y'], alpha=0.5, color='blue', label='Nodes')
plt.scatter(service_point_locations['X'], service_point_locations['Y'], alpha=0.5, color='red', label='Service Point Locations')
plt.title('Scatter Plot of Nodes and Service Point Locations Coordinates')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.legend()
plt.grid(True)
plt.show()

# Plotting 'X' and 'Y' coordinates for "Nodes", "Service Point Locations", and "Edges" on the same plot for
# comprehensive analysis
plt.figure(figsize=(14, 9))

# Nodes
plt.scatter(nodes['X'], nodes['Y'], alpha=0.3, color='blue', label='Nodes')

# Service Point Locations
plt.scatter(service_point_locations['X'], service_point_locations['Y'], alpha=0.3, color='red', label='Service Point Locations')

# Edges
for _, row in edges.iterrows():
    plt.plot([row['X1'], row['X2']], [row['Y1'], row['Y2']], color='green', linewidth=0.5)  # plotting lines for roads

plt.title('Plot of Nodes, Service Point Locations, and Edges (Roads)')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.legend()
plt.grid(True)
plt.show()

#population density
# Filter out squares with no population data to avoid skewing the visualization
filtered_cbs_squares_data = CBS_Squares.dropna(subset=['Population'])

# Plotting population density using the 'X' and 'Y' coordinates
plt.figure(figsize=(12, 8))
scatter = plt.scatter(filtered_cbs_squares_data['X'], filtered_cbs_squares_data['Y'],
                      s=filtered_cbs_squares_data['Population']/10,  # scale sizes to a manageable range
                      c=filtered_cbs_squares_data['Population'], cmap='viridis', alpha=0.6, edgecolor='black')
plt.colorbar(scatter, label='Population')
plt.title('Population Density Across CBS Squares')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.grid(True)
plt.show()

# visualisation of different socioeconomic factors vs. location

# Handling missing data for visualization
filtered_cbs_squares_data['Median household income'] = pd.to_numeric(
    filtered_cbs_squares_data['Median household income'].str.extract('(\d+)')[0], errors='coerce')

# Create plots
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(18, 12))

# Median Household Income
income_plot = axes[0, 0].scatter(filtered_cbs_squares_data['X'], filtered_cbs_squares_data['Y'],
                                 s=filtered_cbs_squares_data['Population']/10,  # scale by population size
                                 c=filtered_cbs_squares_data['Median household income'], cmap='coolwarm', alpha=0.6,
                                 edgecolor='black')
fig.colorbar(income_plot, ax=axes[0, 0], label='Median Household Income (in k€)')
axes[0, 0].set_title('Median Household Income Distribution')
axes[0, 0].set_xlabel('X Coordinate')
axes[0, 0].set_ylabel('Y Coordinate')
axes[0, 0].grid(True)

# Social Housing Percentage
social_housing_plot = axes[0, 1].scatter(filtered_cbs_squares_data['X'], filtered_cbs_squares_data['Y'],
                                         s=filtered_cbs_squares_data['Population']/10,  # scale by population size
                                         c=filtered_cbs_squares_data['Social housing %'], cmap='Greens', alpha=0.6,
                                         edgecolor='black')
fig.colorbar(social_housing_plot, ax=axes[0, 1], label='Social Housing %')
axes[0, 1].set_title('Social Housing Percentage Distribution')
axes[0, 1].set_xlabel('X Coordinate')
axes[0, 1].set_ylabel('Y Coordinate')
axes[0, 1].grid(True)

# Home Ownership Percentage
home_ownership_plot = axes[1, 0].scatter(filtered_cbs_squares_data['X'], filtered_cbs_squares_data['Y'],
                                         s=filtered_cbs_squares_data['Population']/10,  # scale by population size
                                         c=filtered_cbs_squares_data['Home ownership %'], cmap='Oranges', alpha=0.6,
                                         edgecolor='black')
fig.colorbar(home_ownership_plot, ax=axes[1, 0], label='Home Ownership %')
axes[1, 0].set_title('Home Ownership Percentage Distribution')
axes[1, 0].set_xlabel('X Coordinate')
axes[1, 0].set_ylabel('Y Coordinate')
axes[1, 0].grid(True)

# Urbanization Index
urbanization_plot = axes[1, 1].scatter(filtered_cbs_squares_data['X'], filtered_cbs_squares_data['Y'],
                                       s=filtered_cbs_squares_data['Population']/10,  # scale by population size
                                       c=filtered_cbs_squares_data['Urbanization index'], cmap='Purples', alpha=0.6,
                                       edgecolor='black')
fig.colorbar(urbanization_plot, ax=axes[1, 1], label='Urbanization Index')
axes[1, 1].set_title('Urbanization Index Distribution')
axes[1, 1].set_xlabel('X Coordinate')
axes[1, 1].set_ylabel('Y Coordinate')
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()

