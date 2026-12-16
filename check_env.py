"""Check that the environment is ready: python check_env.py"""
import importlib, sys
print("Python", sys.version.split()[0])
ok = True
for m in ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "torch", "spacy", "spacy_curated_transformers", "en_core_web_trf"]:
    try:
        mod = importlib.import_module(m); print(f"  OK   {m:28s}", getattr(mod, "__version__", ""))
    except Exception as e:
        ok = False; print(f"  FAIL {m:28s}", type(e).__name__, str(e)[:80])
import os
print("  data/clinc.json:", "found" if os.path.exists("data/clinc.json") else "MISSING -> run: sh data/download.sh")
print("READY" if ok else "Some packages are missing (rules/TF-IDF/BiLSTM engines still work without spaCy).")
