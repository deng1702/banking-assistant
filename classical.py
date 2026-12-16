"""Paradigm 2: classical machine learning (TF-IDF + linear models)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


class TfidfClassifier:
    def __init__(self, kind="lr", seed=0):
        self.kind, self.seed = kind, seed
        self.name = {"lr": "Classical ML (TF-IDF+LR)", "nb": "Classical ML (TF-IDF+NB)"}[kind]

    def fit(self, texts, labels):
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True, min_df=1)
        clf = LogisticRegression(C=20, max_iter=2000, random_state=self.seed) if self.kind == "lr" else MultinomialNB(alpha=0.05)
        self.pipe = make_pipeline(vec, clf).fit(texts, labels)
        self.classes_ = self.pipe.classes_
        return self

    def predict_proba(self, texts):
        return self.pipe.predict_proba(texts)

    def predict_conf(self, texts):
        p = self.predict_proba(texts)
        return [(self.classes_[i], float(p[k, i])) for k, i in enumerate(p.argmax(1))]

    def top_features(self, intent, k=8):
        """Interpretability helper: strongest n-grams of an intent (LR only)."""
        vec, clf = self.pipe.steps[0][1], self.pipe.steps[1][1]
        names = np.array(vec.get_feature_names_out())
        i = list(self.classes_).index(intent)
        w = clf.coef_[i] if self.kind == "lr" else clf.feature_log_prob_[i]
        return list(names[np.argsort(-w)[:k]])
