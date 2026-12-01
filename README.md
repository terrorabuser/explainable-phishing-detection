# Explainable phishing message detection

Курсовой проект: классификация фишинговых/спам-сообщений с объяснениями вкладов слов (TF-IDF + Logistic Regression + SHAP-стиль атрибуции).

**Студент:** Anton Tkach · **Стек:** Python 3.10+, scikit-learn, shap, pandas, Streamlit

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Данные (UCI SMS Spam Collection)
python scripts/download_data.py
python scripts/prepare_data.py

# 2) Обучение + оценка
python scripts/train.py
python scripts/evaluate.py

# 3) CLI-предсказание (язык UI по умолчанию — RU; --lang en для английского)
python scripts/predict.py "URGENT: verify your account at http://secure-pay-update.com"
python scripts/predict.py --lang en "URGENT: verify your account at http://secure-pay-update.com"

# 4) Streamlit demo (переключатель Русский / English в сайдбаре, по умолчанию RU)
streamlit run app/streamlit_app.py
```

Без сети (smoke на маленьком fixture):

```bash
python scripts/prepare_data.py --sample
python scripts/train.py
python scripts/evaluate.py
```

Тесты:

```bash
pip install pytest
PYTHONPATH=. pytest -q
```

## Docker

Образ сам готовит sample-данные и обучает Logistic Regression при сборке. Streamlit слушает порт **8501**.

```bash
# из корня проекта
docker compose up --build
```

Откройте http://localhost:8501

Полезные команды:

```bash
docker compose up --build -d   # фон
docker compose logs -f         # логи
docker compose down            # остановить
```

CLI внутри контейнера:

```bash
docker compose exec phishing-demo python scripts/predict.py "URGENT: verify your account"
```

## Layout

| Path | Role |
|------|------|
| `src/` | preprocess, TF-IDF, models, explain, eval |
| `scripts/` | download / prepare / train / evaluate / predict |
| `app/streamlit_app.py` | paste message → label + top features |
| `data/sample/` | tiny fixture for offline/CI |
| `data/raw/`, `data/processed/` | downloaded & split data |
| `models/` | saved pipelines (`*.joblib`) |
| `reports/` | `metrics.json`, explanation examples, figures |

## Dataset

**Primary (MVP):** [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (English SMS; labels `ham` / `spam`).  
Используется как публичный, воспроизводимый прокси для phishing/smishing в учебном пайплайне. Источник и лицензия UCI указываются в курсовой.

Метки в коде: `0 = legitimate/ham`, `1 = phishing/spam`.

## Models

- **Primary:** TF-IDF (1–2 grams) + Logistic Regression (`class_weight=balanced`)
- **Compare:** Random Forest on the same features
- **Explain:** linear feature contributions (coef × tf-idf) for LR; SHAP Explainer fallback for non-linear models

## Reproducibility

- `random_seed=42` (train/test split & models)
- Metrics written to `reports/metrics.json`
- Example explanations: `reports/explanation_examples.json`

## UI language (RU / EN)

- Streamlit: переключатель в сайдбаре, **по умолчанию русский**.
- CLI: `--lang ru|en` (default `ru`).
- Строки вынесены в `src/i18n.py`. Метки классов: «фишинг/спам» / «легитимное» и EN-эквиваленты.

## Notes / open choices

- Обучающий корпус пока **английский SMS** (решение Антона: UI bilingual, датасет EN не блокируем).
- Email-phishing или RU-корпус — отдельный шаг; меняется загрузчик данных.
- Демо рассчитано на локальный Streamlit; хостинг не обязателен.
