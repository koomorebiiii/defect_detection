## 🔍 Нейросетевой контроль качества на производтстве

Машалкина Мария Сергеевна  
Группа 5132704/30801

## 🚀 Быстрый старт

1. **Клонируйте репозиторий**
```bash
git clone <repository-url>
cd defect_detection_dagm
```
2. **Скачайте датасет**

    - Получите доступ к Dataset DAGM 2007 (https://conferences.mpi-inf.mpg.de/dagm/2007/prizes.html)
    - Распакуйте данные в папку data/dagm2007/

3. **Установите зависимости**
```bash
pip install -r requirements.txt
```

## 📊 Структура проекта
```
defect_detection_dagm/
├── data/                    # Данные DAGM 2007
├── src/                     # Исходный код
├── scripts/                 # Скрипты для запуска
├── interfaces/              # Веб-интерфейсы
├── models/                  # Обученные модели
├── results/                 # Результаты
├── requirements.txt         # Зависимости Python
└── README.md               # Документация
```

## 🎯 Основные скрипты
## 🏋️ Обучение модели

```bash
python scripts/train_simple_fixed.py --class 1 --epochs 20
```

##🌐 Веб-интерфейс
```bash
python interfaces/factory_gradio.py
# После запуска откройте в браузере: http://localhost:7861
```

## Очистка результатов
```bash
# Удалить результаты предыдущих запусков
rm -rf results/*
```