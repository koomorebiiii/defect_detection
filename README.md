🔍 Нейросетевой контроль качества на производтстве

📦 Установка
bash
# 1. Установите зависимости
pip install -r requirements.txt


🚀 Быстрый старт
Обучение модели
bash
python scripts/train_simple_fixed.py --class 1 --epochs 20
--class - номер класса (1-10)

--epochs - количество эпох обучения

--loss - функция потерь (bce/dice/focal)

Пакетная обработка (терминал)
bash
python scripts/batch_process.py --input data/dagm2007/Class1/Test --output results/batch

Веб-интерфейс
bash
python interfaces/factory_gradio.py  
# Открыть: http://localhost:7861

## 📥 Скачивание данных

1. Скачайте датасет DAGM 2007: https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007
2. Распакуйте архивы в папку `data/dagm2007/`

📁 Структура проекта
text
defect_detection_dagm/
├── data/              # Данные DAGM
├── src/               # Исходный код
├── scripts/           # Скрипты для запуска
├── interfaces/        # Веб-интерфейсы
├── models/            # Обученные модели
├── results/           # Результаты
├── requirements.txt
└── README.md

⚙️ Параметры
bash
--img-size 128      # Размер изображения
--batch-size 4      # Размер батча
--threshold 0.3     # Порог обнаружения дефекта
--device cpu/cuda   # Устройство для вычислений
