# Воспроизведение

Основные команды — в [README](../README.md#запуск). Все выходные пути должны быть новыми.
Данные и release-код проверяются по контрольным суммам.

## Ресурсы

Обучение и прогноз используют один или два потока. На Windows процесс получает
пониженный приоритет. Перед запуском можно ограничить численные библиотеки:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
```

## Проверка готового ответа

После `predict` в новом процессе:

```powershell
uv run bootcamp-answer check --model artifacts/run/model --output artifacts/run/submission.csv --report artifacts/run/reproduction.json --threads 2
```

Команда `verify` из README отдельно сверяет шаблон, пары, fingerprint и каждое
место top-10. Эти команды проверяют воспроизводимость и формат, но не знают скрытые метки.

## Эксперименты

```powershell
uv run python -m experiments.capacity --output artifacts/new_capacity --threads 2
uv run python -m experiments.peer_search --output artifacts/new_peers --threads 2
uv run python -m experiments.peer_search --late-check --output artifacts/new_late_check --threads 2
```

Первый скрипт проверяет 100–1200 деревьев на 87 признаках. Второй сравнивает
87 и 96 признаков при фиксированных 575 деревьях на днях 2/3. `--late-check`
только оценивает тот же зафиксированный вариант на дне 4, без нового выбора.
Каждый запуск обучает модели заново и не отправляет ответы в Stepik.

## Архив кода

```powershell
uv run python scripts/package_solution.py --output dist/bootcamp-solution.zip
```

Архив не содержит данные и модели. `MANIFEST.json` перечисляет SHA-256 и размер
каждого файла. В JSON-отчётах абсолютный корень заменяется на `<PROJECT_ROOT>/...`.
Для сдачи кода на шаге 4 нужен доступный репозиторий или этот архив.
