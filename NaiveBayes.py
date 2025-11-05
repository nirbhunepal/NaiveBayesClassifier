import math
from collections import defaultdict


class NaiveBayes:
    def __init__(self, alpha=1):
        self.alpha = alpha

        self.word_count_spam = defaultdict(int)
        self.word_count_ham = defaultdict(int)

        self.total_words_spam = 0
        self.total_words_ham = 0

        self.spam_prior = 0
        self.ham_prior = 0

        self.vocab = set()

    def train(self, messages, labels):
        for message, label in zip(messages, labels):
            if label == 1:
                for word in message:
                    self.word_count_spam[word] += 1
                    self.total_words_spam += 1
                    self.vocab.add(word)
            else:
                for word in message:
                    self.word_count_ham[word] += 1
                    self.total_words_ham += 1
                    self.vocab.add(word)
        total_messages = len(labels)
        self.spam_prior = sum(1 for l in labels if l == 1) / total_messages
        self.ham_prior = sum(1 for l in labels if l == 0) / total_messages

    def predict_one(self, message):
        spam_score = math.log(self.spam_prior)
        ham_score = math.log(self.ham_prior)

        vocab_size = len(self.vocab)

        for word in message:
            word_spam_prob = (self.word_count_spam[word] + self.alpha) / (
                        self.total_words_spam + self.alpha * vocab_size)
            spam_score += math.log(word_spam_prob)

            word_ham_prob = (self.word_count_ham[word] + self.alpha) / (self.total_words_ham + self.alpha * vocab_size)
            ham_score += math.log(word_ham_prob)

        return 1 if spam_score > ham_score else 0

    def predict(self, messages):
        predictions = []
        for message in messages:
            pred = self.predict_one(message)
            predictions.append(pred)
        return predictions





