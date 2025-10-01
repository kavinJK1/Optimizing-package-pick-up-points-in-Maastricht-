import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import data_import
import os


def create_heat_map(df, title):
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[float, int])
    if numeric_df.empty:
        print(f"No numeric data to display for {title}")
        return

    # Calculate correlation matrix
    corr = numeric_df.corr()

    # Create heat map
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
    plt.title(f'Correlation Matrix for {title}')
    plt.show()


# 1. Distribution of Numerical Features
dataframes = data_import.import_data("data.xlsx")
cbs_squares = dataframes['CBS Squares']
# Fill missing values in CBS Squares
for x in cbs_squares.index:
    cbs_squares = data_import.fill_missing_with_closest(cbs_squares, x)


# Create a directory to save plots
os.makedirs('eda_plots', exist_ok=True)

# 1. Distribution of Numerical Features

# Histograms
for column in cbs_squares.select_dtypes(include=[np.number]).columns:
    plt.figure(figsize=(10, 6))
    sns.histplot(cbs_squares[column], kde=True)
    plt.title(f'Distribution of {column}')
    plt.savefig(f'eda_plots/distribution_{column}.png')
    plt.close()

# Boxplots
for column in cbs_squares.select_dtypes(include=[np.number]).columns:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=cbs_squares[column])
    plt.title(f'Boxplot of {column}')
    plt.savefig(f'eda_plots/boxplot_{column}.png')
    plt.close()

# 2. Relationships Between Variables

# Scatter Plot (e.g., Population vs Median household income)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=cbs_squares, x='Population', y='Median household income')
plt.title('Population vs Median Household Income')
plt.savefig('eda_plots/population_vs_income.png')
plt.close()

# Pair Plot
sns.pairplot(cbs_squares.select_dtypes(include=[np.number]))
plt.savefig('eda_plots/pairplot.png')
plt.close()

# 3. Correlation Analysis

# Correlation Heatmap
plt.figure(figsize=(12, 10))
correlation_matrix = cbs_squares.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Matrix')
plt.savefig('eda_plots/correlation_matrix.png')
plt.close()

# 4. Categorical Data Analysis

# Example categorical feature analysis (if any categorical data exists in cbs_squares)
# Assuming we have a categorical column 'Category'
if 'Category' in cbs_squares.columns:
    plt.figure(figsize=(10, 6))
    sns.countplot(x=cbs_squares['Category'])
    plt.title('Count Plot of Category')
    plt.savefig('eda_plots/countplot_category.png')
    plt.close()

# 5. Geospatial Analysis

# Scatter plot of service points on a map
service_points = dataframes['Service Point Locations']
plt.figure(figsize=(10, 6))
sns.scatterplot(data=service_points, x='longitude', y='latitude', hue='location_type')
plt.title('Service Points Locations')
plt.savefig('eda_plots/service_points_locations.png')
plt.close()

# Scatter plot of CBS squares (customer locations) on a map
plt.figure(figsize=(10, 6))
sns.scatterplot(data=cbs_squares, x='X', y='Y', hue='Population')
plt.title('Customer Locations by Population Density')
plt.savefig('eda_plots/customer_locations.png')
plt.close()

# 6. Distance Analysis

# Scatter Plot of Distance to Service Points vs Population
plt.figure(figsize=(10, 6))
sns.scatterplot(data=cbs_squares, x='min_distance_to_sp', y='Population')
plt.title('Distance to Service Points vs Population')
plt.savefig('eda_plots/distance_to_sp_vs_population.png')
plt.close()

# Scatter Plot of Distance to Service Points vs Parcel Pickup Rate
# Assuming 'pickup_rate' is a derived column that shows the pickup rate
if 'pickup_rate' in cbs_squares.columns:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=cbs_squares, x='min_distance_to_sp', y='pickup_rate')
    plt.title('Distance to Service Points vs Pickup Rate')
    plt.savefig('eda_plots/distance_to_sp_vs_pickup_rate.png')
    plt.close()