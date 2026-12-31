"""TF-IDF + logistic regression baseline router for CLINC150."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

RANDOM_SEED = 42
MAX_ITERATIONS = 1000


def train_baseline(texts: list[str], labels: list[int]) -> Pipeline:
    """Fit a TF-IDF vectorizer and logistic regression classifier on the given texts."""
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "classifier",
                LogisticRegression(max_iter=MAX_ITERATIONS, random_state=RANDOM_SEED),
            ),
        ]
    )
    model.fit(texts, labels)
    return model


def predict_intents(model: Pipeline, texts: list[str]) -> list[int]:
    """Return one predicted intent label ID per text, as plain Python ints."""
    return model.predict(texts).tolist()
