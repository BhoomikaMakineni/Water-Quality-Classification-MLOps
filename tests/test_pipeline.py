
from src.water_pipeline import (
    load_data,
    preprocess_data,
    train_models,
    evaluate_models
)


def test_data_loading():
    data = load_data()
    assert not data.empty
    assert "water_quality" in data.columns


def test_preprocessing():
    data = load_data()
    X_train, X_test, y_train, y_test, prep, encoder = (
        preprocess_data(data)
    )

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_model_training_and_performance():
    data = load_data()
    X_train, X_test, y_train, y_test, prep, encoder = (
        preprocess_data(data)
    )

    models = train_models(X_train, y_train, prep)
    results = evaluate_models(models, X_test, y_test)

    assert "Random Forest" in results
    assert results["Random Forest"]["Accuracy"] >= 0.60
    assert results["Random Forest"]["F1-score"] >= 0.60
