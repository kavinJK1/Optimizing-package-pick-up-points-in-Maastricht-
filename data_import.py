import pandas as pd
import numpy as np


def import_data(file_path):
    sheets_dict = pd.read_excel(file_path, sheet_name=None)
    return sheets_dict


def check_missing_values(df_dict):
    for name, df in df_dict.items():
        print(f"Checking missing values in {name}...")
        if df.isnull().values.any():
            missing_info = df.isnull().sum()
            print(f"Missing values found in {name}:\n{missing_info}\n")
        else:
            print(f"No missing values found in {name}\n")


def fill_missing_with_closest(df, node_index):
    target_x, target_y = df.loc[node_index, 'X'], df.loc[node_index, 'Y']
    distances = np.sqrt((df['X'] - target_x) ** 2 + (df['Y'] - target_y) ** 2)
    distances[node_index] = np.inf
    closest_indices = distances.argsort()
    missing_columns = df.columns[df.iloc[node_index].isna()]
    for col in missing_columns:
        non_missing_values = []
        for idx in closest_indices:
            if pd.api.types.is_numeric_dtype(df[col]):
                if not np.isnan(df.at[idx, col]):
                    non_missing_values.append(df.at[idx, col])
            else:
                if pd.notna(df.at[idx, col]):
                    non_missing_values.append(df.at[idx, col])
            if len(non_missing_values) == 4:
                break
        if non_missing_values:
            if pd.api.types.is_numeric_dtype(df[col]):
                df.at[node_index, col] = round(np.mean(non_missing_values))
            else:
                df.at[node_index, col] = pd.Series(non_missing_values).mode()[0]
    return df


def fill_median_household_income(cbs_squares, file_path):
    original_data = pd.read_excel(file_path, sheet_name='CBS Squares')
    median_household_income_mode = original_data['Median household income'].mode()[0]
    cbs_squares['Median household income'] = cbs_squares['Median household income'].fillna(median_household_income_mode)
    return cbs_squares


def process_cbs_squares(file_path):
    dataframes = import_data(file_path)
    cbs_squares = dataframes['CBS Squares']
    for x in cbs_squares.index:
        cbs_squares = fill_missing_with_closest(cbs_squares, x)
    missing_info_cbs = cbs_squares.isnull().sum()
    print(f"Missing values in CBS Squares after filling:\n{missing_info_cbs}\n")
    cbs_squares = fill_median_household_income(cbs_squares, file_path)
    cbs_squares.to_excel('cleaned_cbs_squares.xlsx', index=False)
    return cbs_squares
