from sklearn.linear_model import LogisticRegression


def get_model(config):
    """
    Return the machine learning model based on the configuration.
    """
    model_name = config["model"]["name"]

    if model_name == "logistic_regression":
        model = LogisticRegression(random_state=config["training"]["random_state"])
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model