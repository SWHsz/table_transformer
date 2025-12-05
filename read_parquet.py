# read parquet

import pandas as pd
def read_parquet(file_path: str) -> pd.DataFrame:
    """
    Reads a Parquet file and returns its contents as a pandas DataFrame.

    Parameters:
    file_path (str): The path to the Parquet file.

    Returns:
    pd.DataFrame: The contents of the Parquet file as a DataFrame.
    """
    return pd.read_parquet(file_path)

# Example usage:
df = read_parquet('Train_for_denoiser_450K.parquet')
print(df.head())