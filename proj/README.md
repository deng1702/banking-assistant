# convassess - testbed for comparing NLP paradigms in conversational assistants
Master thesis project (Deng Hanze). Task: open-set intent recognition on CLINC150 (banking + credit_cards, 30 intents + OOS).

## 1. Installation (Python 3.12 recommended)
    python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, smaller CPU build
    pip install -r requirements.txt
    sh data/download.sh        # Windows: download the URL in that file to data/clinc.json
    python check_env.py

The RoBERTa pipeline `en_core_web_trf` is not published on PyPI; requirements.txt installs it from the
official GitHub release wheel (direct URL, ~450 MB). If the URL install fails, download the wheel in a
browser from https://github.com/explosion/spacy-models/releases/tag/en_core_web_trf-3.8.0 and run
`pip install path/to/en_core_web_trf-3.8.0-py3-none-any.whl`.
Without it the rules, TF-IDF and BiLSTM engines still work: install only `requirements-core.txt`.

## 2. Run
    python -m convassess.assistant --engine classical --demo      # scripted demo (engines: rules|classical|neural|transformer)
    python -m convassess.assistant --engine rules                 # interactive chat
    python -m convassess.run_experiments                          # full study, ~10 min on 1 CPU -> results/results.json
    python -m convassess.make_figures all                         # figures/*.png

results/human_eval_sheet.csv is the blinded sheet for the human rating study (not yet rated).
