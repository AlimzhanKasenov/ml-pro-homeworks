# ML Pro Homeworks

Репозиторий домашних заданий по курсу Machine Learning.

## Домашние задания

### HW01 — Gradient Boosting

Сравнение алгоритмов градиентного бустинга на задаче предсказания оттока клиентов Telco Customer Churn.

В работе выполнены:

- Exploratory Data Analysis (EDA);
- обработка пропущенных значений;
- Feature Engineering;
- кодирование категориальных признаков при помощи LabelEncoder;
- разделение данных на train/test;
- обучение GradientBoostingClassifier;
- обучение XGBoost;
- обучение CatBoost;
- обучение LightGBM;
- сравнение моделей с параметрами по умолчанию;
- подбор гиперпараметров с RandomizedSearchCV;
- 5-fold Stratified Cross-Validation;
- финальное сравнение настроенных моделей.

## Результаты моделей с параметрами по умолчанию

| Model | ROC-AUC |
|---|---:|
| GradientBoosting | 0.8387 |
| LightGBM | 0.8271 |
| CatBoost | 0.8260 |
| XGBoost | 0.8067 |

Лучший результат с параметрами по умолчанию показал GradientBoostingClassifier.

## Результаты после настройки гиперпараметров

| Model | ROC-AUC |
|---|---:|
| XGBoost | 0.8383 |
| CatBoost | 0.8381 |
| GradientBoosting | 0.8365 |
| LightGBM | 0.8350 |

Среди настроенных моделей лучший результат на test-выборке показал XGBoost.

Наибольший прирост после настройки гиперпараметров также получил XGBoost: ROC-AUC увеличился примерно с 0.8067 до 0.8383.

При этом GradientBoostingClassifier с параметрами по умолчанию показал ROC-AUC 0.8387, что оказалось немного выше результата настроенного XGBoost.

## Структура проекта

```text
ml-pro-homeworks/
├── hw01_boosting/
│   ├── data/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── notebooks/
│       └── hw01_boosting.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## HW07 — Web parsing и NLP

Сбор 200 карточек книг с Books to Scrape, TF–IDF с униграммами и биграммами,
подбор регуляризации логистической регрессии и анализ топ-50 коэффициентов.

## HW08 — Трансформеры на RuCoLA

RuBERT fine-tuning, RuGPT3 zero/few-shot и RuT5 fine-tuning на задаче
лингвистической приемлемости. Baseline выполнен локально; полные transformer-
эксперименты подготовлены для GPU-запуска.

## HW09 — Прогнозирование трафика

Очистка и выравнивание почасового ряда UCI Metro Interstate Traffic Volume,
сравнение baseline, Ridge и HistGradientBoosting, недельный прогноз с интервалом.

## HW10 — Рекомендательная система Amazon

Сравнение Popularity, ItemKNN и EASE на категории Software из Amazon Reviews 2018.
Хронологический leave-one-out, метрики HR@10, MRR@10, NDCG@10 и охват каталога.
[Ноутбук HW10](hw10_amazon_recommender/hw10_amazon_recommender.ipynb)
