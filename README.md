# ML-pipeline: классификация Iris

Учебный воспроизводимый pipeline классификации на встроенном датасете Iris
(scikit-learn). Последовательность шагов:
данные → проверка → split → предобработка → обучение → оценка → сохранение
отчёта. Работает на CPU, без API-ключей и внешних сервисов.

## Запуск

```bash
uv run --with scikit-learn python main.py
uv run --with scikit-learn --with pytest pytest
```

Примеры:

```bash
uv run --with scikit-learn python main.py --model rf --metric f1_macro
uv run --with scikit-learn python main.py --model decision_tree --seed 7 --output artifacts/dt.json
```

## Пример вывода

См. `artifacts/example_report.json`:

```json
{
  "configuration": {
    "dataset": "iris",
    "model": "logreg",
    "metric": "accuracy",
    "test_size": 0.2,
    "random_state": 42
  },
  "model": "LogisticRegression",
  "metric": "accuracy",
  "metric_value": 0.9667,
  "status": "ok"
}
```

Текстовый формат в консоли:

```
=== ML experiment report ===
status       : ok
dataset      : iris
model        : LogisticRegression
metric       : accuracy
metric_value : 0.9667
test_size    : 0.2
random_state : 42
```

## Почему один файл

В проекте 1 датасет, 3 модели, 2 метрики. Разбиение на 6 модулей
(`data.py`, `models.py`, `pipeline.py`…) добавило бы импорты и навигацию без
новой гибкости. `main.py` размечен секциями `# ---------- ... ----------`;
при росте секции выносятся в модули без изменения классов. Это сознательный
отказ от преждевременной модуляризации.

## Обоснование паттернов

### Strategy — модели и метрики через реестры

| Вопрос | Ответ |
|---|---|
| Какая проблема? | Выбор модели и метрики ветвился бы в оркестрации (`if/elif` в `run()`), и каждая новая реализация правила бы `pipeline.py`. |
| Варианты | Функция `train(model)`; условная конструкция в `run()`; Strategy через реестр. |
| Почему выбрали | Добавление модели/метрики = строка в `MODEL_REGISTRY` / `METRIC_REGISTRY`, `run()` не меняется; модель и метрика тестируются отдельно. |
| Цена | Абстрактный класс + реестр; для 3 реализаций окупается, для 1 — был бы оверинжинирингом. |
| Чем проверили | `test_registry_swap_without_pipeline_change` (новая модель без правок pipeline); `test_pipeline_rf_f1` (смена модели и метрики через конфиг). |

### Template Method — каркас Pipeline

| Вопрос | Ответ |
|---|---|
| Какая проблема? | Порядок шагов и инвариант «`fit` только на train» дублировались бы в каждом сценарии и держались бы на дисциплине разработчика. |
| Варианты | Функция `run(config)` с явным порядком вызовов; Template Method с переопределяемыми шагами. |
| Почему выбрали | Инвариант утечки зашит в каркас `Pipeline.run()`; `load_data` переопределяется в `IrisPipeline`, остальные шаги — с дефолтами. |
| Цена | Наследование добавляет связанность; подкласс датасета почти пустой. |
| Чем проверили | `test_scaler_fit_only_on_train` (статистики scaler не меняются после `transform` на test); `test_pipeline_fit_not_see_test` (шпион: `fit_transform` получил ровно train-shape). |

## Отклонённые паттерны

- **Observer** — нет подписчиков на события обучения; логирование проще явным вызовом.
- **Decorator** — обёртки для логирования/тайминга шагов заменяются явными вызовами в `run()`.
- **Builder** — конфиг эксперимента — frozen dataclass, а не объект с опциональными шагами сборки.
- **Singleton** — глобальное состояние мешает тестам и воспроизводимости.
- **Facade** — `Pipeline.run()` уже играет роль фасада; отдельный Facade был бы дублированием.

## Воспроизводимость и отсутствие утечки

- `train_test_split(..., random_state=42, stratify=y)` — фиксированный split.
- `random_state=42` в моделях (`LogisticRegression`, `RandomForestClassifier`, `DecisionTreeClassifier`).
- Препроцессор: `fit_transform` только на train, `transform` на test — инвариант зашит в `Pipeline.run()`.
- Тесты: `test_reproducible`, `test_split_reproducible`, `test_scaler_fit_only_on_train`, `test_pipeline_fit_not_see_test`.

## Структура проекта

```
ml-pipeline/
├── main.py                  # pipeline, паттерны, CLI
├── test_main.py             # тесты
├── README.md
├── pyproject.toml
├── .gitignore
└── artifacts/
    └── example_report.json  # пример вывода запуска
```
