"""Paradigm 4: pre-trained Transformer (RoBERTa-base encoder via spaCy en_core_web_trf) + linear head.

The encoder is frozen (no fine-tuning, no GPU); sentence vectors are mean-pooled word-piece states.
"""
import os, pickle, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_NLP = None
_CACHE_PATH = "results/emb_cache.pkl"
_CACHE = None


def _nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_trf", exclude=["tagger", "parser", "ner", "attribute_ruler", "lemmatizer"])
    return _NLP


def _load_cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = pickle.load(open(_CACHE_PATH, "rb")) if os.path.exists(_CACHE_PATH) else {}
    return _CACHE


def save_cache():
    if _CACHE is not None:
        pickle.dump(_CACHE, open(_CACHE_PATH, "wb"))


def encode(texts, use_cache=True, batch=32):
    cache = _load_cache() if use_cache else {}
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    if todo:
        nlp = _nlp()
        for doc, t in zip(nlp.pipe(todo, batch_size=batch), todo):
            st = doc._.trf_data.last_hidden_layer_state.dataXd  # (n_pieces, dim)
            v = st.mean(0)
            cache[t] = (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)
    return np.stack([cache[t] for t in texts])


def model_size_mb():
    import en_core_web_trf
    root = os.path.dirname(en_core_web_trf.__file__)
    tot = 0
    for dp, _, fs in os.walk(root):
        tot += sum(os.path.getsize(os.path.join(dp, f)) for f in fs)
    return tot / 1e6


class TransformerProbe:
    name = "Transformer (RoBERTa+LR)"

    def __init__(self, C=0.1, seed=0):  # C selected on the validation split (grid 0.01, 0.1, 1)
        self.C, self.seed = C, seed

    def fit(self, texts, labels):
        X = encode(texts)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed)).fit(X, labels)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts, use_cache=True):
        return self.clf.predict_proba(encode(texts, use_cache=use_cache))

    def predict_conf(self, texts, use_cache=True):
        p = self.predict_proba(texts, use_cache)
        return [(self.classes_[i], float(p[k, i])) for k, i in enumerate(p.argmax(1))]
