import joblib

from app.data import load_config, load_data, split_data
from app.features import create_pipeline
from app.model import get_model
from app.evaluate import evaluate_model
from app.utils import create_directories

def train():
    """
    Train and evaluate the machine learning model.
    """

    # Load configuration
    config = load_config()

    create_directories()

    # Load dataset
    df = load_data(config)

    # Split data
    X_train, X_test, y_train, y_test = split_data(df, config)

    # Preprocessing pipeline
    pipeline = create_pipeline()

    X_train = pipeline.fit_transform(X_train)
    X_test = pipeline.transform(X_test)

    # Load model
    model = get_model(config)

    # Train model
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, config["output"]["model_path"])

    print(f"Model saved to {config['output']['model_path']}")

    # Evaluate model
    evaluate_model(model, X_test, y_test, config)


if __name__ == "__main__":
    train()