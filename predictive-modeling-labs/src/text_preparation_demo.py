# -*- coding: utf-8 -*-

"""
Demonstra o fluxo de preparação de texto:
- tokenização/limpeza implícitas via CountVectorizer/TfidfVectorizer
- remoção de stopwords (inglês)
- representação Bag of Words e TF‑IDF
Gera um CSV com a matriz esparsa e um gráfico simples de frequências.
"""
import pathlib, pandas as pd, matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

OUTPUT = pathlib.Path(__file__).resolve().parents[1]/"output"
OUTPUT.mkdir(exist_ok=True, parents=True)

def main():
    docs = [
        "Win cash now!!! Limited offer for you",
        "Meeting moved to 10am, please confirm your attendance",
        "Cheap meds available, buy now and save big",
        "Project status: model training and evaluation completed",
        "Exclusive deal just for you, click and win prizes",
        "Standup notes: data preprocessing and feature selection done"
    ]
    labels = [1,0,1,0,1,0]  # 1=spam, 0=ham (apenas para ilustração)

    bow = CountVectorizer(stop_words="english", lowercase=True)
    X_bow = bow.fit_transform(docs)

    tfidf = TfidfVectorizer(stop_words="english", lowercase=True)
    X_tfidf = tfidf.fit_transform(docs)

    # Frequências das top 20 palavras (BoW)
    freqs = X_bow.sum(axis=0).A1
    vocab = bow.get_feature_names_out()
    top_idx = freqs.argsort()[::-1][:20]
    top_words = [(vocab[i], int(freqs[i])) for i in top_idx]

    plt.figure()
    plt.bar([w for w,_ in top_words], [c for _,c in top_words])
    plt.xticks(rotation=45, ha="right")
    plt.title("Top palavras (BoW)")
    plt.tight_layout()
    plt.savefig(OUTPUT/"02_top_words_bow.png")
    plt.close()

    # Salva representações
    pd.DataFrame(X_bow.toarray(), columns=vocab).to_csv(OUTPUT/"02_bow_matrix.csv", index=False)
    pd.DataFrame(X_tfidf.toarray(), columns=tfidf.get_feature_names_out()).to_csv(OUTPUT/"02_tfidf_matrix.csv", index=False)
    print("[OK] text_preparation_demo concluído. Artefatos em ./output")

if __name__ == "__main__":
    main()
