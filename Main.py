from DataLoader import DataLoader
from NaiveBayes import NaiveBayes
from EvaluationMetrics import EvaluationMetrics

def main():
    data_loader = DataLoader(use_stopwords=True, remove_punctuation=True)

    messages, labels = data_loader.load_data("data/SMSSpamCollection.txt")
    X_train, y_train, X_test, y_test = data_loader.split_data(messages, labels)
    model = NaiveBayes()
    model.train(X_train, y_train)
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    metrics = EvaluationMetrics()
    train_results = metrics.compute_metrics(y_train, train_predictions)
    test_results = metrics.compute_metrics(y_test, test_predictions)
    print("Training Results:", train_results)
    print("Testing Results:", test_results)

    with open("results.log", "w") as f:
        f.write("===== Naive Bayes Spam Classifier Results =====\n\n")
        f.write(f"Total Training Samples: {len(X_train)}\n")
        f.write(f"Total Testing Samples: {len(X_test)}\n\n")

        f.write("---- Training Performance ----\n")
        for key, value in train_results.items():
            f.write(f"{key}: {value}\n")

        f.write("\n---- Testing Performance ----\n")
        for key, value in test_results.items():
            f.write(f"{key}: {value}\n")




if __name__ == "__main__":
    main()