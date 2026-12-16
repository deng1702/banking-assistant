"""Interactive demonstration: a text conversational assistant with a selectable NLP engine.

Usage:  python -m convassess.assistant --engine classical
        python -m convassess.assistant --engine rules --demo
"""
import argparse, sys
from .data import load_clinc, build_task
from .metrics import tune_threshold
from .responses import RESPONSES, FALLBACK

DEMO = ["I lost my visa card yesterday", "whats the routing number for my account", "how can I raise my credit limit",
        "pay my electric bill please", "tell me a joke about cats", "when does my crdit card expire"]


def build_engine(kind):
    raw = load_clinc(); T = build_task(raw)
    tx = [t for t, _ in T["train"]]; ly = [l for _, l in T["train"]]
    if kind == "rules":
        from .rules import RuleBasedClassifier as C; m = C().fit(tx, ly)
    elif kind == "classical":
        from .classical import TfidfClassifier as C; m = C("lr").fit(tx, ly)
    elif kind == "neural":
        from .neural import BiLSTMAttention as C; m = C().fit(tx, ly)
    elif kind == "transformer":
        from .transformer import TransformerProbe as C; m = C().fit(tx, ly)
    else:
        raise SystemExit("unknown engine")
    vt = [l for _, l in T["val_in"]]
    thr = tune_threshold(vt, m.predict_conf([t for t, _ in T["val_in"]]), m.predict_conf(T["val_oos"]))
    return m, thr


def reply(m, thr, text):
    (intent, conf), = m.predict_conf([text])
    if intent is None or conf < thr:
        return FALLBACK, "oos", conf
    return RESPONSES[intent], intent, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="classical", choices=["rules", "classical", "neural", "transformer"])
    ap.add_argument("--demo", action="store_true", help="run scripted conversation and exit")
    a = ap.parse_args()
    m, thr = build_engine(a.engine)
    print(f"[engine={a.engine}, rejection threshold={thr:.3f}] type 'quit' to exit")
    src = iter(DEMO) if a.demo else None
    while True:
        try:
            q = next(src) if src else input("you> ")
        except (StopIteration, EOFError):
            break
        if q.strip().lower() in {"quit", "exit"}:
            break
        r, intent, conf = reply(m, thr, q)
        if a.demo:
            print("you>", q)
        print(f"bot> {r}   [intent={intent}, conf={conf:.2f}]")


if __name__ == "__main__":
    main()
