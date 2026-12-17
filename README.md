# RegressionLib

Учебная библиотека на C++17 для обучения моделей линейной и логистической регрессии методом градиентного спуска. Реализована в рамках курсовой работы по ООП.

## Возможности

- **Модели**: линейная (`LinearRegression`) и логистическая (`LogisticRegression`) регрессия.
- **Оптимизаторы**: `SGD`, `Momentum`, `Adam` (создание через `OptimizerFactory`).
- **Регуляризация**: `L1` (Lasso), `L2` (Ridge).
- **Работа с данными**: чтение CSV (`CSVReader`) и стандартизация признаков (`StandardScaler`).
- **Метрики**: MSE, $R^2$, Accuracy, Log-Loss.
- **Тестирование**: юнит-тесты на базе GoogleTest (подтягивается автоматически через `FetchContent`).

## Структура проекта

```text
├── CMakeLists.txt
├── include/
│   ├── DataUtils.h
│   ├── Metrics.h
│   ├── Models.h
│   ├── Optimizer.h
│   ├── Regularizer.h
│   └── Types.h
├── src/
│   ├── DataUtils.cpp
│   ├── main.cpp
│   ├── Metrics.cpp
│   ├── Models.cpp
│   ├── Optimizer.cpp
│   └── Regularizer.cpp
└── tests/
    └── tests.cpp
```

## Сборка

Требования: компилятор с поддержкой C++17, CMake $\ge 3.16$.

### Linux / macOS

```bash
cmake -B build
cmake --build build
```

*(Убедитесь, что файл конфигурации называется `CMakeLists.txt` с заглавной `M`.)*

### Windows (MinGW)

```powershell
cmake -G "MinGW Makefiles" -B build
cmake --build build
```

Если при загрузке GoogleTest возникает ошибка проверки SSL-сертификата:

```powershell
$env:CMAKE_TLS_VERIFY="0"
```

## Запуск

### Демо-режим

Без аргументов программа создаёт тестовый файл `housing_demo.csv`, обучает линейную регрессию и выводит метрики:

```bash
./build/app        # Linux / macOS
.\build\app.exe    # Windows
```

### Свои данные

```text
./build/app <csv_path> [model] [optimizer] [regularizer] [lr] [epochs] [lambda]
```

| Параметр | Возможные значения | По умолчанию |
| --- | --- | --- |
| `csv_path` | путь к CSV (последний столбец — целевая переменная $y$) | `housing_demo.csv` |
| `model` | `linear`, `logistic` | `linear` |
| `optimizer` | `sgd`, `momentum`, `adam` | `adam` |
| `regularizer` | `none`, `l1`, `l2` | `none` |
| `lr` | положительное число | `0.05` |
| `epochs` | целое положительное число | `500` |
| `lambda` | неотрицательное число | `0.001` |

Пример:

```bash
./build/app data.csv logistic adam l2 0.01 1000 0.001
```

## Запуск тестов

```bash
./build/unit_tests        # Linux / macOS
.\build\unit_tests.exe    # Windows
```