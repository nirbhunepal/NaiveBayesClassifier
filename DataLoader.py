import random
import re
from collections import defaultdict

from nltk.stem import PorterStemmer

class DataLoader:
    def __init__(self, use_stopwords: bool, remove_punctuation: bool, lowercase: bool = True, stem: bool = True, test_size: float = 0.2, seed: int = 42):
        self.use_stopwords = use_stopwords
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.stem = stem
        self.test_size = test_size
        self.seed = seed

    def preprocess(self, text):
        if self.lowercase:
            text = text.lower()

        if self.remove_punctuation:
            text = re.sub(r'[^\w\s]', '', text)

        tokens = text.split()

        if self.use_stopwords:
            basic_stopwords = {"the", "a", "an", "is", "and", "to", "in", "at", "for", "of", "on", "with", "this", "that", "it", "as", "be"}
            tokens = [word for word in tokens if word not in basic_stopwords]

        # Stemming
        if self.stem:
            stemmer = PorterStemmer()
            tokens = [stemmer.stem(word) for word in tokens]

        return tokens

    def load_data(self, path):
        messages = []
        labels = []
        with open(path, 'r', encoding='utf-8') as file:
            for line in file:
                line = line.strip()
                parts = line.split('\t')

                if len(parts) != 2:
                    continue

                label = parts[0]
                text = parts[1]

                if label == 'spam':
                    labels.append(1)
                else:
                    labels.append(0)

                processed_tokens = self.preprocess(text)
                messages.append(processed_tokens)

        return messages, labels

    def split_data(self, messages, labels):
        data = list(zip(messages, labels))
        random.seed(self.seed)
        random.shuffle(data)

        messages, labels = zip(*data)

        split = int(len(messages) * (1 - self.test_size))

        messages_train = messages[:split]
        labels_train = labels[:split]
        messages_test = messages[split:]
        labels_test = labels[split:]

        return messages_train, labels_train, messages_test, labels_test




