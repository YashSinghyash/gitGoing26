from src.data import load_data
from src.model import train_model

def test_train_model_runs_and_reasonable_accuracy():
    train_df, val_df = load_data()
    result = train_model(train_df, val_df)
    # On synthetic separable data, we expect decent accuracy
    assert result.val_accuracy >= 0.7