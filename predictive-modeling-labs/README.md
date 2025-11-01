# 📦 Predictive Modeling Labs — Análise e Modelagem Preditiva

Repositório de estudos **end‑to‑end** inspirado nos slides de *Análise e Modelagem Preditiva* e *Engenharia de Atributos*.
Traz exemplos práticos de **pipeline**, **engenharia de atributos**, **texto (BoW/Tf‑idf)**,
**desbalanceamento**, **detecção de anomalias**, **seleção de atributos** e **implantação simplificada**.

## 🧭 Roteiro rápido
- `src/pipeline_basic.py` — Pipeline em 7 etapas (dados → métrica → otimização → “deploy”).
- `src/feature_selection_demo.py` — Filtro, *wrapper* e embutida.
- `src/text_preparation_demo.py` — Bag of Words / TF‑IDF e pré‑processamento textual.
- `src/imbalance_demo.py` — SMOTE e comparação de métricas.
- `src/anomaly_detection_demo.py` — IsolationForest para outliers.
- `src/pipeline_spam_nb.py` — Classificador simples (Naïve Bayes) para **spam** (toy dataset).
- `src/main.py` — Executa todos os exemplos em sequência.

> Dica: Todos os scripts salvam artefatos e gráficos em `output/`.

## 🧩 Como os exemplos se conectam aos slides
- **Processo de 7 etapas** (problema → dados → visualização → preparação → treino/avaliação →
  otimização → distribuição): implementado em `src/pipeline_basic.py`. Veja também o diagrama e a
  descrição das 7 etapas nos slides de *Análise e Modelagem Preditiva*.  
- **Desafios** (dados não estruturados, desbalanceamento, anomalias): cobertos por
  `text_preparation_demo.py`, `imbalance_demo.py` e `anomaly_detection_demo.py`.
- **Pipeline do scikit‑learn**: usamos `Pipeline` e `GridSearchCV`.
- **Engenharia de Atributos** e **Seleção de Atributos** (filtro/wrapper/embutida): `feature_selection_demo.py`.

## ▶️ Executando localmente
```bash
# 1) (opcional) criar venv
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

# 2) instalar dependências
pip install -r requirements.txt

# 3) rodar tudo
python -m src.main
```

Ou execute módulos individuais, por exemplo:
```bash
python -m src.pipeline_basic
python -m src.text_preparation_demo
python -m src.imbalance_demo
python -m src.anomaly_detection_demo
python -m src.feature_selection_demo
python -m src.pipeline_spam_nb
```

## 📦 Estrutura
```
predictive-modeling-labs/
├── data/                # coloque datasets extras se quiser
├── notebooks/           # espaço para Jupyter notebooks
├── output/              # artefatos e gráficos gerados
├── src/
│   ├── anomaly_detection_demo.py
│   ├── feature_selection_demo.py
│   ├── imbalance_demo.py
│   ├── pipeline_basic.py
│   ├── pipeline_spam_nb.py
│   ├── text_preparation_demo.py
│   └── main.py
└── requirements.txt
```

## 📚 Referências nos slides
- Processo de ciência de dados em **7 etapas**; **pipeline** no scikit‑learn; 
  desafios como **desbalanceamento**, **anomalias** e **texto**.
- Engenharia de atributos: **eliminação**, **integração**, **limpeza**, **transformação** e
  **seleção** (filtro/wrapper/embutida).
