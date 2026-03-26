from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

# Keywords for each category (used by baseline model)
KEYWORDS = {
    'Technical': ['hardware', 'computer', 'disk', 'cpu', 'memory', 'system', 'drive', 'pc', 'motherboard'],
    'Billing':   ['medical', 'doctor', 'patient', 'health', 'disease', 'hospital', 'medicine', 'treatment'],
    'Account':   ['hockey', 'team', 'player', 'game', 'score', 'season', 'league', 'goal', 'coach'],
    'General':   ['government', 'political', 'policy', 'president', 'law', 'rights', 'vote', 'people']
}


def keyword_predict(texts):
    """Rule-based baseline — assigns label based on keyword match count."""
    predictions = []
    for text in texts:
        scores = {label: 0 for label in KEYWORDS}
        for label, words in KEYWORDS.items():
            for word in words:
                if word in text:
                    scores[label] += 1
        # Pick highest scoring label, default to General
        best = max(scores, key=scores.get)
        predictions.append(best if scores[best] > 0 else 'General')
    return predictions


def build_lr_pipeline():
    """TF-IDF + Logistic Regression pipeline."""
    return Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ('clf',   LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])


def build_svm_pipeline():
    """TF-IDF + LinearSVC pipeline."""
    return Pipeline([
        ('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ('clf',   LinearSVC(max_iter=1000, class_weight='balanced'))
    ])


def train_and_predict(pipeline, X_train, X_test, y_train):
    """Fit pipeline on train set and return test predictions."""
    pipeline.fit(X_train, y_train)
    return pipeline.predict(X_test)