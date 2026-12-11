![Ранжирование объявлений](docs/assets/header.svg)

# Ранжирование объявлений

CatBoostRanker упорядочивает кандидатов внутри `search_id` по линейному NDCG@10.
Финальная конфигурация: **96 признаков, 575 деревьев, глубина 6, шаг 0.05**.

**Stepik: 0.29733137 на 10 466 выдачах — результат прежней модели с 87 признаками.**
Финальная 96-признаковая версия на Stepik ещё не отправлялась.
[Внешняя оценка](reports/external_evaluation.json).

## Запуск

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/). Поместите официальные
`train.csv.gz`, `test.csv.gz`, `sample_submission.csv` в
`materials/DS Bootcamp Classic ML + LLM 27w1/`. Упаковщик уже включён.

```powershell
uv sync --locked --python 3.12
uv run python -m unittest discover -s tests -v
uv run bootcamp-answer fit --model artifacts/run/model --threads 2
uv run bootcamp-answer predict --model artifacts/run/model --output artifacts/run/submission.csv --report artifacts/run/prediction.json --threads 2
uv run bootcamp-answer pack --submission artifacts/run/submission.csv --output artifacts/run/submission-top10.txt
uv run bootcamp-answer verify --submission artifacts/run/submission.csv --packed artifacts/run/submission-top10.txt --report artifacts/run/verification.json
```

Используйте новые выходные пути. Готовый ответ: `artifacts/run/submission-top10.txt`.
Альтернатива uv: `python -m pip install -e .`, затем команды без `uv run`.
[Повторная проверка, ресурсы и архив](docs/reproduce.md).

## Почему эта модель

- Числа, категории, история, текст и контекст выдачи объединены в одном CatBoostRanker.
- IDF обучается только на train. Метки в признаках не используются.
- Девять новых признаков сравнивают `pctr` одного объявления в разных выдачах того же дня.
  Это пакетный сигнал: нужны все кандидаты дня, для онлайн-прогноза он не подходит.
- 575 деревьев зафиксированы для честной абляции. Проверенные 1000 деревьев не прошли
  заранее заданное правило замены: на дне 3 интервал прироста включал ноль.
  [Число деревьев](docs/capacity_experiment.md).

| Модель; 575 деревьев | День 2 | День 3 | День 4 |
| --- | ---: | ---: | ---: |
| Базовая, 87 признаков | 0.3065542 | 0.2930592 | 0.2992424 |
| + повторные показы, 96 | **0.3094410** | **0.3141131** | **0.3274699** |
| Прирост | +0.0028868 | +0.0210539 | +0.0282275 |
| Парный 95% bootstrap-интервал | [0.0002224; 0.0057880] | [0.0177127; 0.0240126] | [0.0249378; 0.0316559] |

Обучение: день 0 → проверка 2; дни 0–1 → проверка 3; дни 0–2 → проверка 4.
Между частями пропущен день. Дни 2/3 использовались в разработке; день 4 —
отдельная поздняя проверка уже выбранного варианта без подбора.
[Методология](docs/methodology.md) ·
[Курс и GitHub-решения](docs/review_20261211.md).

## Состав

```text
src/bootcamp_ranker/    данные, признаки, CatBoost, метрика, ответ
src/bootcamp_pipeline/  итоговые 96 признаков, конфигурация, fit/predict/verify
src/bootcamp_runtime/   ограничение ресурсов
experiments/           абляции числа деревьев и повторных показов
tests/                 синтетические проверки и полный цикл
docs/                  обоснование и запуск
reports/               доказательства, без скрытых меток и обученных моделей
```

Параметры: [model.json](src/bootcamp_pipeline/model.json). Данные и модели не входят
в Git или архив кода. [Устройство и контракты](docs/architecture.md).
