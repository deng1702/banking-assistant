"""Paradigm 3: neural sequence models (BiLSTM encoder with attention, trained from scratch)."""
import re, random, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

TOK = re.compile(r"[a-z0-9$']+|[^\sa-z0-9]")


def tok(s):
    return TOK.findall(s.lower())


class _Net(nn.Module):
    def __init__(self, V, C, emb=100, hid=128, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(2 * hid, C)

    def forward(self, x):
        mask = x != 0
        h, _ = self.rnn(self.drop(self.emb(x)))
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e9)
        a = F.softmax(a, dim=1).unsqueeze(-1)
        return self.out(self.drop((a * h).sum(1)))


class BiLSTMAttention:
    name = "Neural seq. (BiLSTM+attention)"

    def __init__(self, epochs=30, seed=0, lr=3e-3, bs=32):
        self.epochs, self.seed, self.lr, self.bs = epochs, seed, lr, bs

    def _enc(self, texts, maxlen=32):
        X = np.zeros((len(texts), maxlen), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.vocab.get(w, 1) for w in tok(t)][:maxlen]
            X[i, :len(ids)] = ids
        return torch.from_numpy(X)

    def fit(self, texts, labels):
        torch.manual_seed(self.seed); random.seed(self.seed); np.random.seed(self.seed)
        torch.set_num_threads(1)
        words = sorted({w for t in texts for w in tok(t)})
        self.vocab = {w: i + 2 for i, w in enumerate(words)}
        self.classes_ = sorted(set(labels))
        y = torch.tensor([self.classes_.index(l) for l in labels])
        X = self._enc(texts)
        self.net = _Net(len(self.vocab) + 2, len(self.classes_))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        n = len(texts)
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.bs):
                idx = perm[i:i + self.bs]
                xb = X[idx].clone()
                drop = (torch.rand(xb.shape) < 0.1) & (xb != 0)  # word dropout
                xb[drop] = 1
                opt.zero_grad()
                F.cross_entropy(self.net(xb), y[idx]).backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            out.append(F.softmax(self.net(self._enc(texts[i:i + 256])), dim=1).numpy())
        return np.concatenate(out)

    def predict_conf(self, texts):
        p = self.predict_proba(texts)
        return [(self.classes_[i], float(p[k, i])) for k, i in enumerate(p.argmax(1))]

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())
