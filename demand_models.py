import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from sklearn.feature_selection import RFE
from sklearn.neighbors import NearestNeighbors
import pickle
import matplotlib.pyplot as plt
import data_import
import geopandas as gpd
import plotly.express as px
from pandas.plotting import parallel_coordinates
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam

pd.set_option('display.max_columns', None)


def import_prepare_data(file_path):
    data = data_import.import_data(file_path)
    cbs_squares = data['CBS Squares']
    cbs_squares = data_import.process_cbs_squares(file_path)
    cbs_squares = data_import.fill_median_household_income(cbs_squares, file_path)
    data['CBS Squares'] = cbs_squares
    return data


def visualizations(data):
    cbs_squares = data['CBS Squares']
    # Create an interactive scatter plot with more data
    fig = px.scatter(
        cbs_squares,
        x='X',
        y='Y',
        size='Population',
        color='Median household income',
        hover_name='Square',
        hover_data={
            'Population': True,
            'Male': True,
            'Female': True,
            'Age0-14': True,
            'Age15-24': True,
            'Age25-44': True,
            'Age45-64': True,
            'Age65+': True,
            'Households': True,
            'Single-person households': True,
            'Multi-person households w/o kids': True,
            'Single parent households': True,
            'Two-parent households': True,
            'Houses': True,
            'Home ownership %': True,
            'Rental %': True,
            'Social housing %': True,
            'Vacant houses': True,
            'Avg. home value k€': True,
            'Urbanization index': True,
            'Median household income': True,
            'Percentage low income households': True,
            'Percentage high income households': True,
            'Distance nearest supermarket in km': True,
            'Median household income': False  # Hide the legend
        },
        title='Interactive Scatter Plot of CBS Squares',
        labels={'X': 'Longitude', 'Y': 'Latitude'},
        size_max=15
    )

    fig.update_layout(showlegend=False)
    fig.show()
    fig.write_html('interactive_scatter_plot.html')


    # Create a GeoDataFrame
    gdf = gpd.GeoDataFrame(cbs_squares, geometry=gpd.points_from_xy(cbs_squares.X, cbs_squares.Y))

    # Plot the bubble map
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    gdf.plot(ax=ax, color='lightgrey')
    gdf.plot(ax=ax, marker='o', color='blue', markersize=gdf['Percentage low income households'] * 10, alpha=0.5,
             legend=True)
    plt.title('Bubble Map of Low-Income Households in Maastricht')
    plt.show()

    # Select relevant columns for parallel coordinates plot
    demographic_columns = ['Age0-14', 'Age15-24', 'Age25-44', 'Age45-64', 'Age65+']
    demographic_data = cbs_squares[demographic_columns].copy()
    demographic_data['CBS Square'] = cbs_squares['Square']

    # Plot the parallel coordinates
    plt.figure(figsize=(12, 8))
    parallel_coordinates(demographic_data, 'CBS Square', colormap='viridis', alpha=0.5)
    plt.title('Parallel Coordinates Plot of Age Distribution by CBS Square')
    plt.xlabel('Age Groups')
    plt.ylabel('Percentage')
    plt.xticks(rotation=90)
    plt.show()

    # Mapping income categories to numeric values for normalization
    income_mapping = {
        "60-80 above middle": 70,
        "60-100 above middle to high": 80,
        "40-80 middle to above middle": 60,
        "20-40 below middle": 30,
        "40-60 midden": 50,
        "20-60 below middle to middle": 40
    }

    # Apply the mapping to the 'Median household income' column
    cbs_squares['Median household income numeric'] = cbs_squares['Median household income'].map(income_mapping)

    # Select relevant columns for radar chart
    socio_economic_columns = ['Median household income numeric', 'Home ownership %', 'Rental %', 'Social housing %',
                              'Percentage low income households', 'Percentage high income households']
    socio_economic_data = cbs_squares[socio_economic_columns].dropna()

    # Normalize the data
    socio_economic_data_normalized = (socio_economic_data - socio_economic_data.min()) / (
            socio_economic_data.max() - socio_economic_data.min())

    # Number of variables
    categories = list(socio_economic_data_normalized.columns)
    N = len(categories)

    # What will be the angle of each axis in the plot?
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    # Plot radar chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for i, row in socio_economic_data_normalized.iterrows():
        values = row.values.flatten().tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=1, linestyle='solid', label=f'Square {i}')
        ax.fill(angles, values, alpha=0.1)

    plt.xticks(angles[:-1], categories, color='grey', size=8)
    plt.title('Radar Chart of Socio-Economic Indicators by CBS Square')
    plt.show()



def assign_cbs_squares_to_service_points(cbs_squares, service_points):
    nn = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(service_points[['X', 'Y']])
    distances, indices = nn.kneighbors(cbs_squares[['X', 'Y']])
    cbs_squares['Service Point ID'] = service_points.loc[indices.flatten(), 'Location ID'].values
    return cbs_squares


def create_interaction_features(cbs_squares):
    cbs_squares['Male_to_Female_Ratio'] = cbs_squares['Male'] / (cbs_squares['Female'] + 1e-9)
    cbs_squares['Mean_Age'] = (cbs_squares['Age0-14'] * 7 + cbs_squares['Age15-24'] * 19.5 + cbs_squares[
        'Age25-44'] * 34.5 + cbs_squares['Age45-64'] * 54.5 + cbs_squares['Age65+'] * 72.5) / (
                                      cbs_squares['Population'] + 1e-9)
    cbs_squares['Households_per_Population'] = cbs_squares['Households'] / (cbs_squares['Population'] + 1e-9)
    cbs_squares['Vacant_Houses_per_Households'] = cbs_squares['Vacant houses'] / (cbs_squares['Households'] + 1e-9)
    cbs_squares['Income_inequality'] = cbs_squares['Percentage high income households'] - cbs_squares[
        'Percentage low income households']
    cbs_squares['Age_Group_Ratio_0_24'] = (cbs_squares['Age0-14'] + cbs_squares['Age15-24']) / (
            cbs_squares['Population'] + 1e-9)
    cbs_squares['Age_Group_Ratio_25_44'] = cbs_squares['Age25-44'] / (cbs_squares['Population'] + 1e-9)
    cbs_squares['Age_Group_Ratio_45_plus'] = (cbs_squares['Age45-64'] + cbs_squares['Age65+']) / (
            cbs_squares['Population'] + 1e-9)
    return cbs_squares


def aggregate_demographic_data(cbs_squares):
    demographic_columns = [
        'Population', 'Male', 'Female', 'Age0-14', 'Age15-24', 'Age25-44',
        'Age45-64', 'Age65+', 'Households', 'Single-person households', 'Multi-person households w/o kids',
        'Single parent households', 'Two-parent households', 'Houses', 'Home ownership %', 'Rental %',
        'Social housing %', 'Vacant houses', 'Avg. home value k€', 'Urbanization index',
        'Percentage low income households', 'Percentage high income households',
        'Distance nearest supermarket in km', 'Male_to_Female_Ratio', 'Mean_Age',
        'Households_per_Population', 'Vacant_Houses_per_Households', 'Income_inequality',
        'Age_Group_Ratio_0_24', 'Age_Group_Ratio_25_44', 'Age_Group_Ratio_45_plus'
    ]
    aggregated_data = cbs_squares.groupby('Service Point ID')[demographic_columns].mean().reset_index()
    return aggregated_data


def generate_temporal_features(deliveries, pickups):
    # Melt deliveries and pickups data to long format
    deliveries_long = deliveries.melt(id_vars=['day\\location'], var_name='Location ID', value_name='Deliveries')
    pickups_long = pickups.melt(id_vars=['day\\location'], var_name='Location ID', value_name='Pickups')

    # Rename 'day\\location' to 'Day' and adjust to be actual days
    deliveries_long = deliveries_long.rename(columns={'day\\location': 'Day'})
    pickups_long = pickups_long.rename(columns={'day\\location': 'Day'})

    # Convert 'Day' to integer
    deliveries_long['Day'] = deliveries_long['Day'].astype(int)
    pickups_long['Day'] = pickups_long['Day'].astype(int)

    # Create a Date column based on 'Day'
    deliveries_long['Date'] = pd.to_datetime('2023-01-01') + pd.to_timedelta(deliveries_long['Day'] - 1, unit='D')
    pickups_long['Date'] = pd.to_datetime('2023-01-01') + pd.to_timedelta(pickups_long['Day'] - 1, unit='D')

    deliveries_long['DayOfWeek'] = deliveries_long['Date'].dt.dayofweek
    pickups_long['DayOfWeek'] = pickups_long['Date'].dt.dayofweek

    return deliveries_long, pickups_long


def integrate_temporal_features(service_points, deliveries_long, pickups_long):
    avg_deliveries_by_day = deliveries_long.groupby(['Location ID', 'DayOfWeek'])['Deliveries'].mean().unstack(
        fill_value=0)
    avg_pickups_by_day = pickups_long.groupby(['Location ID', 'DayOfWeek'])['Pickups'].mean().unstack(fill_value=0)

    summary_deliveries = deliveries_long.groupby('Location ID')['Deliveries'].agg(
        ['mean', 'std', 'min', 'max']).reset_index()
    summary_pickups = pickups_long.groupby('Location ID')['Pickups'].agg(['mean', 'std', 'min', 'max']).reset_index()

    service_points = service_points.merge(avg_deliveries_by_day, on='Location ID', how='left',
                                          suffixes=('', '_avg_day'))
    service_points = service_points.merge(avg_pickups_by_day, on='Location ID', how='left', suffixes=('', '_avg_day'))
    service_points = service_points.merge(summary_deliveries, on='Location ID', how='left', suffixes=('', '_summary'))
    service_points = service_points.merge(summary_pickups, on='Location ID', how='left', suffixes=('', '_summary'))

    return service_points


def feature_engineering(data, aggregated_cbs_squares):
    service_points = data['Service Point Locations']
    deliveries = data['At-home Deliveries']
    pickups = data['Service Point Parcels Picked Up']

    deliveries_long, pickups_long = generate_temporal_features(deliveries, pickups)

    service_points = integrate_temporal_features(service_points, deliveries_long, pickups_long)

    service_points = service_points.merge(aggregated_cbs_squares, left_on='Location ID', right_on='Service Point ID',
                                          how='left')
    return service_points, deliveries_long, pickups_long


def recursive_feature_elimination(X, y, n_features_to_select=20):
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rfe = RFE(estimator=model, n_features_to_select=n_features_to_select)
    rfe.fit(X, y)
    selected_features = X.columns[rfe.support_].tolist()
    return selected_features


def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} Performance:")
    print(f"MSE: {mse}")
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")
    print(f"R²: {r2}")


def train_model(X, y, features, model_type="rf"):
    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    elif model_type == "xgb":
        model = xgb.XGBRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    elif model_type == "gb":
        model = GradientBoostingRegressor(n_estimators=200, random_state=42)

    # Time-based train-test split
    split_date = '2023-10-01'
    X_train = X[X['Date'] < split_date][features]
    X_test = X[X['Date'] >= split_date][features]
    y_train = y[X['Date'] < split_date]
    y_test = y[X['Date'] >= split_date]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    evaluate_model(y_test, y_pred, model_type.upper())

    return model


def train_neural_network(X, y, features, learning_rate=0.001, epochs=100, batch_size=100):
    # Define the keras model
    model = Sequential()
    model.add(Dense(256, input_dim=len(features), activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(1))

    # Compile the keras model
    model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=learning_rate))

    # Time-based train-test split
    split_date = '2023-10-01'
    X_train = X[X['Date'] < split_date][features]
    X_test = X[X['Date'] >= split_date][features]
    y_train = y[X['Date'] < split_date]
    y_test = y[X['Date'] >= split_date]

    # Fit the keras model on the dataset
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)

    # Evaluate the keras model
    y_pred = model.predict(X_test)
    evaluate_model(y_test, y_pred.flatten(), "Neural Network")

    return model


if __name__ == "__main__":
    # Load and process the data
    file_path = "data.xlsx"
    data = import_prepare_data(file_path)
    visualizations(data)
    cbs_squares = data['CBS Squares']

    # Assign CBS Squares to Service Points
    service_points = data['Service Point Locations']
    cbs_squares = assign_cbs_squares_to_service_points(cbs_squares, service_points)

    # Create interaction features in CBS squares
    cbs_squares = create_interaction_features(cbs_squares)

    # Aggregate Demographic Data
    aggregated_cbs_squares = aggregate_demographic_data(cbs_squares)

    # Perform Feature Engineering
    processed_data, deliveries_long, pickups_long = feature_engineering(data, aggregated_cbs_squares)

    # Expand demographic data to match daily entries
    processed_data_daily = pd.merge(deliveries_long[['Date', 'DayOfWeek', 'Location ID']], processed_data,
                                    left_on='Location ID',
                                    right_on='Location ID', how='left')

    print(processed_data_daily.head())

    # Define Features
    features = [
        'Population_x', 'Male', 'Female', 'Mean_Age', 'Households',
        'Single-person households', 'Multi-person households w/o kids', 'Single parent households',
        'Two-parent households', 'Houses', 'Home ownership %', 'Rental %', 'Social housing %',
        'Vacant houses', 'Avg. home value k€', 'Urbanization index',
        'Percentage low income households', 'Percentage high income households',
        'Distance nearest supermarket in km', 'Male_to_Female_Ratio', 'Households_per_Population',
        'Vacant_Houses_per_Households', 'Income_inequality', 'Age_Group_Ratio_0_24',
        'Age_Group_Ratio_25_44', 'Age_Group_Ratio_45_plus', 'DayOfWeek'
    ]

    # Prepare data for training
    X = processed_data_daily[features + ['Date']]
    y_pickups = pickups_long['Pickups']
    y_deliveries = deliveries_long['Deliveries']

    # Perform RFE on the dataset
    selected_features_pickup = recursive_feature_elimination(X[features], y_pickups, n_features_to_select=10)
    selected_features_delivery = recursive_feature_elimination(X[features], y_deliveries, n_features_to_select=10)

    print(f"Selected Features for Pickup Model: {selected_features_pickup}")
    print(f"Selected Features for Delivery Model: {selected_features_delivery}")

    # neural network
    print("Training Neural Network Model")
    best_model_nn_pickup = train_neural_network(X, y_pickups, selected_features_pickup)
    best_model_nn_delivery = train_neural_network(X, y_deliveries, selected_features_delivery)


    # Train models for pickups and deliveries
    model_types = ["rf", "xgb", "gb"]

    for model_type in model_types:
        print(f"Training Pickup Model - {model_type.upper()}")
        best_model_pickup = train_model(X, y_pickups, selected_features_pickup, model_type=model_type)

        print(f"Training Delivery Model - {model_type.upper()}")
        best_model_delivery = train_model(X, y_deliveries, selected_features_delivery, model_type=model_type)

        # Save models using pickle
        with open(f'best_{model_type}_pickup.pkl', 'wb') as file:
            pickle.dump(best_model_pickup, file)

        with open(f'best_{model_type}_delivery.pkl', 'wb') as file:
            pickle.dump(best_model_delivery, file)


