# -*- coding: utf-8 -*-

"""
Classificador Naïve Bayes para "spam" em um dataset toy (sem internet).
Se quiser usar um corpus real, coloque arquivos em ./data/spam/ e ./data/ham/.
"""
import pathlib, json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

BASE = pathlib.Path(__file__).resolve().parents[1]
OUTPUT = BASE/"output"
OUTPUT.mkdir(exist_ok=True, parents=True)

def load_toy():
    texts = [
        "Win a free iPhone now, click this link to claim",
        "Team sync at 14:00 about data pipeline status",
        "Earn $$$ working from home, limited time offer",
        "Reminder: doctor's appointment at 9am tomorrow",
        "Exclusive deal just for you, buy now and save big",
        "Quarterly report attached, please review"
    ]
    y = [1,0,1,0,1,0]  # 1=spam
    return texts, y

def main():
    texts, y = load_toy()
    Xtr, Xte, ytr, yte = train_test_split(texts, y, test_size=0.33, random_state=42, stratify=y)

    vec = TfidfVectorizer(stop_words="english")
    Xtr_vec = vec.fit_transform(Xtr)
    Xte_vec = vec.transform(Xte)

    clf = MultinomialNB()
    clf.fit(Xtr_vec, ytr)
    ypred = clf.predict(Xte_vec)

    rep = classification_report(yte, ypred, output_dict=True)
    (OUTPUT/"06_spam_nb_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[OK] pipeline_spam_nb concluído. Relatório em ./output")

if __name__ == "__main__":
    main()
