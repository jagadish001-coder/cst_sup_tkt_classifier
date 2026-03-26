import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# 4 categories mapped to support ticket types
CATEGORIES = [
    'comp.sys.ibm.pc.hardware',  # Technical
    'talk.politics.misc',         # General
    'sci.med',                    # Billing (proxy)
    'rec.sport.hockey'            # Account (proxy)
]

LABEL_MAP = {
    'comp.sys.ibm.pc.hardware': 'Technical',
    'talk.politics.misc':        'General',
    'sci.med':                   'Billing',
    'rec.sport.hockey':          'Account'
}

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def clean_text(text):
    """Lowercase, remove punctuation, stopwords, and lemmatize."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return ' '.join(tokens)


def load_data():
    """Load 20 Newsgroups dataset and return cleaned train/test splits."""
    train_raw = fetch_20newsgroups(
        subset='train', categories=CATEGORIES,
        remove=('headers', 'footers', 'quotes')
    )
    test_raw = fetch_20newsgroups(
        subset='test', categories=CATEGORIES,
        remove=('headers', 'footers', 'quotes')
    )

    # Map numeric labels to friendly names
    target_names = train_raw.target_names
    train_labels = [LABEL_MAP[target_names[t]] for t in train_raw.target]
    test_labels  = [LABEL_MAP[target_names[t]] for t in test_raw.target]

    # Clean text
    X_train = [clean_text(t) for t in train_raw.data]
    X_test  = [clean_text(t) for t in test_raw.data]

    return X_train, X_test, train_labels, test_labels


def get_tfidf_features(X_train, X_test):
    """Fit TF-IDF on train, transform both splits."""
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    return X_train_tfidf, X_test_tfidf, vectorizer