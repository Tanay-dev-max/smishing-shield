"""Feature extraction + model factory shared by training, research experiments and the API.

Two TF-IDF views of the SAME cleaned text are concatenated:
  word 1-2-grams        - captures phrases ("kyc update", "turant band")
  char_wb 2-5-grams     - robust to spelling variation in romanised Hindi/Tamil ("jeeta/jita"),
                          to Tamil/Hindi agglutination, and to character-level evasion.
`features` can be "word", "char" or "word+char" (ablation in research_experiments.py).
"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import RANDOM_STATE
from .preprocess import clean_text, clean_text_raw


def make_vectorizer(features: str = "word+char", normalize: bool = True):
    prep = clean_text if normalize else clean_text_raw
    word = TfidfVectorizer(preprocessor=prep, token_pattern=r"\S+", ngram_range=(1, 2),
                           min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(preprocessor=prep, analyzer="char_wb", ngram_range=(2, 5),
                           min_df=3, sublinear_tf=True, max_features=60000)
    if features == "word":
        return word
    if features == "char":
        return char
    return FeatureUnion([("word", word), ("char", char)])


def make_pipeline(clf, features: str = "word+char", normalize: bool = True):
    return Pipeline([("tfidf", make_vectorizer(features, normalize)), ("clf", clf)])


def get_models():
    return {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=3000, C=10, class_weight="balanced"),
        "SVM (Linear)": CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                                n_jobs=-1, random_state=RANDOM_STATE),
    }
