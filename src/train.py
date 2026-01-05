from src.data import load_data
from src.model import train_model

def main():
    train_df, val_df = load_data()
    result = train_model(train_df, val_df)
    print(f"Validation accuracy: {result.val_accuracy:.3f}")

if __name__ == "__main__":
    main()