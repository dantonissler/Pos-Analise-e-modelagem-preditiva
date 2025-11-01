# -*- coding: utf-8 -*-

import importlib

modules = [
    "src.pipeline_basic",
    "src.text_preparation_demo",
    "src.imbalance_demo",
    "src.anomaly_detection_demo",
    "src.feature_selection_demo",
    "src.pipeline_spam_nb",
]

def run_mod(name):
    m = importlib.import_module(name)
    if hasattr(m, "main"):
        print(f"[RUN] {name}")
        m.main()
    else:
        print(f"[WARN] {name} não possui função main()")

def main():
    for m in modules:
        run_mod(m)

if __name__ == "__main__":
    main()
