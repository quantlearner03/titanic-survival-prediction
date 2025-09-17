import pandas as pd

def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds family-related features to the Titanic dataset.

    Parameters:
    df (pd.DataFrame): The input DataFrame containing Titanic data.

    Returns:
    pd.DataFrame: The DataFrame with added family-related features.
    """
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    return df