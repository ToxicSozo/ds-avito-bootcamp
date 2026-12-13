# Воспроизведение и поставка

Python 3.12. Установка и команды fit, predict, pack, verify — в README.
Запускайте из корня репозитория с активированным окружением.
Данные: `data/`. Другой каталог: `--data-dir`.

## Проверка сохранённого прогноза

```bash
bootcamp-answer check --model artifacts/run/model --output artifacts/run/submission.csv --report artifacts/run/reproduction.json --threads 2
```

`check` загружает модель и IDF, заново строит тестовые признаки и требует точного совпадения каждого score с CSV.
`verify` декодирует компактный ответ, сверяет пары, fingerprint и весь top-10.
Обе команды работают без скрытых меток. Качество на тесте не оценивают.

Комплект: `model.cbm`, `lexical_state.json`, `metadata.json`.
Метаданные фиксируют схему признаков, параметры, входные файлы и исходники.
Изменение кода модели меняет fingerprint. Старый комплект отклоняется; обучите модель в новом каталоге.

## Повторение экспериментов

```bash
python -m experiments.capacity --output artifacts/new_capacity --threads 2
python -m experiments.peer_search --output artifacts/new_peers --threads 2
python -m experiments.peer_search --late-check --output artifacts/new_late_check --threads 2
```

`capacity`: 100–1200 деревьев, 87 признаков.
`peer_search`: 87 против 96 признаков, 575 деревьев, дни 2/3.
`--late-check`: тот же вариант на дне 4, без нового выбора.
Скрипты сохраняют конфигурацию, прогнозы, метрики, парные интервалы и контрольные суммы в новый каталог.
Данные и результаты расчётов исключены из Git.

`--threads` задаёт один или два потока CatBoost.
Windows: пониженный приоритет процесса. macOS/Linux: приоритет не меняется.

## Архив для передачи

```bash
python scripts/package_solution.py --output dist/bootcamp-solution.zip
```

В архив входят только явно перечисленные исходники, тесты, инструкции, конфигурация и упаковщик.
`MANIFEST.json`: размер и SHA-256 каждого файла.
Данные, модели, окружения и локальные результаты исключены. Перезапись архива запрещена.
