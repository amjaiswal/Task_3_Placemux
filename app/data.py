import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path="config/config.yaml"):
    """
    Load configuration from YAML file.
    """
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config


def load_data(config):
    """
    Load dataset from the configured path.
    """
    data_path = config["data"]["path"]
    df = pd.read_csv(data_path)

    # Remove the Id column if it exists
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    return df


def split_data(df, config):
    """
    Split dataset into training and testing sets.
    """
    X = df.drop(columns=["Species"])
    y = df["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=y,
    )

    return X_train, X_test, y_train, y_test