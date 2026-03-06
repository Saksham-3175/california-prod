from src.data_loader import load_data, clean_data, split_data
from src.train import train
from src.evaluate import evaluate

def main():
    print("Loading data...")
    df = load_data()
    df = clean_data(df)

    print("Data laoded and cleaned. Now splitting data...")
    train_set, test_set = split_data(df)

    print("Training model...")
    model,pipeline, _, __ = train(train_set)

    print("Evaluating model...")
    evaluate(model, pipeline, test_set)

if __name__ == "__main__":
    main()