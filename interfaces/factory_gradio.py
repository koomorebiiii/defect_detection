import gradio as gr
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import sys
import os
import glob
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from pathlib import Path
import shutil
import threading
import time

# Добавляем путь к src
sys.path.append('src')

# --- КОНФИГУРАЦИЯ ---
# Автоматически находим последнюю модель
def find_latest_model():
    model_files = glob.glob("models/best_model_simple_class1_*.pth")
    if model_files:
        return sorted(model_files)[-1]
    return None

MODEL_PATH = find_latest_model()
IMG_SIZE = 128
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ ДЛЯ МОНИТОРИНГА ---
monitoring_active = False
processing_stats = {
    "total": 0,
    "ok": 0,
    "defect": 0,
    "last_update": datetime.now()
}

# --- ЗАГРУЗКА МОДЕЛИ ---
def load_model():
    """Загружает обученную модель"""
    try:
        from models import SimpleDefectDetector
        
        model = SimpleDefectDetector(in_channels=3, out_channels=1)
        
        if MODEL_PATH and os.path.exists(MODEL_PATH):
            print(f"📂 Загрузка модели: {MODEL_PATH}")
            checkpoint = torch.load(MODEL_PATH, map_location='cpu')
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(DEVICE)
            model.eval()
            return model
        else:
            return None
            
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return None

# --- ОБРАБОТКА ОДНОГО ИЗОБРАЖЕНИЯ ---
def process_single_image(image):
    """Обрабатывает одно изображение"""
    try:
        # Загружаем модель
        if 'model' not in process_single_image.__dict__:
            process_single_image.model = load_model()
        
        model = process_single_image.model
        
        if model is None:
            return {"status": "error", "message": "Модель не загружена"}
        
        # Трансформации
        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
        
        # Предсказание
        with torch.no_grad():
            image_tensor = transform(image).unsqueeze(0).to(DEVICE)
            prediction = model(image_tensor).cpu()
        
        # Анализ
        pred_np = prediction[0][0].numpy()
        binary_mask = (pred_np > 0.3).astype(np.float32)
        
        defect_pixels = binary_mask.sum()
        defect_percentage = (defect_pixels / binary_mask.size) * 100
        
        return {
            "status": "success",
            "defect_percentage": float(defect_percentage),
            "defect_pixels": int(defect_pixels),
            "has_defect": defect_pixels > 20 and defect_percentage > 1.0
        }
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

# --- ПАКЕТНАЯ ОБРАБОТКА ---
def batch_process_folder(folder_path, progress=gr.Progress()):
    """Обрабатывает все изображения в папке"""
    try:
        if not os.path.exists(folder_path):
            return None, "❌ Папка не существует"
        
        # Находим все изображения
        image_extensions = ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
        
        if not image_files:
            return None, "❌ В папке нет изображений"
        
        results = []
        
        for i, img_path in enumerate(progress.tqdm(image_files, desc="Обработка")):
            try:
                image = Image.open(img_path).convert('RGB')
                result = process_single_image(image)
                
                if result["status"] == "success":
                    results.append({
                        "filename": os.path.basename(img_path),
                        "defect_percentage": result["defect_percentage"],
                        "defect_pixels": result["defect_pixels"],
                        "status": "DEFECT" if result["has_defect"] else "OK"
                    })
                else:
                    results.append({
                        "filename": os.path.basename(img_path),
                        "defect_percentage": 0.0,
                        "defect_pixels": 0,
                        "status": "ERROR"
                    })
                
            except Exception as e:
                results.append({
                    "filename": os.path.basename(img_path),
                    "defect_percentage": 0.0,
                    "defect_pixels": 0,
                    "status": "ERROR"
                })
        
        # Создаем DataFrame
        df = pd.DataFrame(results)
        
        # Создаем график
        fig = px.pie(df, names='status', title='Распределение статусов проверки')
        
        # Сводная статистика
        total = len(df)
        ok = len(df[df['status'] == 'OK'])
        defect = len(df[df['status'] == 'DEFECT'])
        error = len(df[df['status'] == 'ERROR'])
        
        summary = f"""
        ## 📊 Сводная статистика:
        
        **Всего обработано:** {total} изображений
        **✅ Без дефектов:** {ok} ({ok/total*100:.1f}%)
        **⚠️  С дефектами:** {defect} ({defect/total*100:.1f}%)
        **❌ Ошибок:** {error}
        
        **Рекомендация:** {'Требуется проверка дефектных изделий' if defect > 0 else 'Все изделия соответствуют стандартам'}
        """
        
        return df, fig, summary
        
    except Exception as e:
        return None, None, f"❌ Ошибка обработки: {str(e)}"

# --- МОНИТОРИНГ В РЕАЛЬНОМ ВРЕМЕНИ ---
def monitor_folder_task(folder_path, update_interval=5):
    """Фоновый поток для мониторинга папки"""
    global monitoring_active, processing_stats
    
    processed_files = set()
    
    while monitoring_active:
        try:
            # Находим новые файлы
            current_files = set(glob.glob(os.path.join(folder_path, "*.png")) + 
                               glob.glob(os.path.join(folder_path, "*.jpg")))
            new_files = current_files - processed_files
            
            for file_path in new_files:
                try:
                    # Обрабатываем файл
                    image = Image.open(file_path).convert('RGB')
                    result = process_single_image(image)
                    
                    # Обновляем статистику
                    processing_stats["total"] += 1
                    if result["status"] == "success":
                        if result.get("has_defect", False):
                            processing_stats["defect"] += 1
                        else:
                            processing_stats["ok"] += 1
                    
                    processing_stats["last_update"] = datetime.now()
                    processed_files.add(file_path)
                    
                    # Сохраняем результат
                    output_dir = "factory_monitoring"
                    os.makedirs(output_dir, exist_ok=True)
                    
                    status = "DEFECT" if result.get("has_defect", False) else "OK"
                    dest_folder = os.path.join(output_dir, status.lower())
                    os.makedirs(dest_folder, exist_ok=True)
                    
                    # Копируем файл
                    shutil.copy2(file_path, os.path.join(dest_folder, os.path.basename(file_path)))
                    
                except Exception as e:
                    print(f"Ошибка обработки {file_path}: {e}")
            
            time.sleep(update_interval)
            
        except Exception as e:
            print(f"Ошибка мониторинга: {e}")
            time.sleep(update_interval)

def start_monitoring(folder_path, update_interval):
    """Начинает мониторинг папки"""
    global monitoring_active
    
    if not os.path.exists(folder_path):
        return "❌ Папка не существует", None
    
    if monitoring_active:
        return "⚠️ Мониторинг уже запущен", None
    
    monitoring_active = True
    
    # Запускаем поток мониторинга
    thread = threading.Thread(
        target=monitor_folder_task,
        args=(folder_path, update_interval),
        daemon=True
    )
    thread.start()
    
    return "✅ Мониторинг запущен", get_monitoring_stats()

def stop_monitoring():
    """Останавливает мониторинг"""
    global monitoring_active
    monitoring_active = False
    return "⏹️ Мониторинг остановлен", get_monitoring_stats()

def get_monitoring_stats():
    """Возвращает текущую статистику"""
    global processing_stats
    
    # Создаем график
    labels = ['OK', 'DEFECT', 'В обработке']
    values = [
        processing_stats["ok"],
        processing_stats["defect"],
        max(0, processing_stats["total"] - processing_stats["ok"] - processing_stats["defect"])
    ]
    
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.3)])
    fig.update_layout(title_text="Статистика мониторинга")
    
    # Статистика
    stats_text = f"""
    ## 📈 Статистика мониторинга:
    
    **Всего обработано:** {processing_stats["total"]}
    **✅ OK:** {processing_stats["ok"]}
    **⚠️  DEFECT:** {processing_stats["defect"]}
    **🕐 Последнее обновление:** {processing_stats["last_update"].strftime('%H:%M:%S')}
    
    **Папка мониторинга:** factory_monitoring/
    """
    
    return fig, stats_text

# --- СОЗДАНИЕ ИНТЕРФЕЙСА ---
def create_factory_interface():
    """Создает веб-интерфейс для производства"""
    
    with gr.Blocks(title="🏭 Контроль качества на производстве", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🏭 Система контроля качества на производственной линии")
        gr.Markdown("### Автоматическая проверка продукции на конвейере")
        
        # Статус системы
        with gr.Row():
            model_status = "✅ Загружена" if MODEL_PATH and os.path.exists(MODEL_PATH) else "❌ Не загружена"
            gr.Markdown(f"**Статус модели:** {model_status}")
            if MODEL_PATH:
                gr.Markdown(f"**Файл:** {os.path.basename(MODEL_PATH)}")
        
        with gr.Tabs():
            # ВКЛАДКА 1: МОНИТОРИНГ В РЕАЛЬНОМ ВРЕМЕНИ
            with gr.Tab("📊 Мониторинг в реальном времени"):
                gr.Markdown("### Автоматический мониторинг папки с изображениями")
                
                with gr.Row():
                    monitor_folder = gr.Textbox(
                        label="Папка для мониторинга",
                        placeholder="C:\\factory\\images\\",
                        value="data/dagm2007/Class1/Test"
                    )
                    scan_interval = gr.Slider(
                        minimum=1, maximum=60, value=5, step=1,
                        label="Интервал проверки (секунды)"
                    )
                
                with gr.Row():
                    start_btn = gr.Button("▶️ Запустить мониторинг", variant="primary")
                    stop_btn = gr.Button("⏹️ Остановить мониторинг", variant="secondary")
                    update_btn = gr.Button("🔄 Обновить статистику")
                
                monitor_status = gr.Markdown(label="Статус мониторинга")
                
                with gr.Row():
                    monitor_plot = gr.Plot(label="Текущая статистика")
                    monitor_stats = gr.Markdown(label="Детальная статистика")
                
                # Обработчики событий
                start_btn.click(
                    fn=start_monitoring,
                    inputs=[monitor_folder, scan_interval],
                    outputs=[monitor_status, monitor_plot]
                )
                
                stop_btn.click(
                    fn=stop_monitoring,
                    outputs=[monitor_status, monitor_plot]
                )
                
                update_btn.click(
                    fn=get_monitoring_stats,
                    outputs=[monitor_plot, monitor_stats]
                )
            
            # ВКЛАДКА 2: ПАКЕТНАЯ ОБРАБОТКА
            with gr.Tab("📁 Пакетная обработка"):
                gr.Markdown("### Обработка всей папки с изображениями")
                
                batch_folder = gr.Textbox(
                    label="Папка с изображениями для обработки",
                    placeholder="C:\\data\\images\\",
                    value="data/dagm2007/Class1/Test"
                )
                
                process_btn = gr.Button("⚡ Обработать всю папку", variant="primary", size="lg")
                
                with gr.Row():
                    batch_results = gr.Dataframe(
                        label="Результаты обработки",
                        headers=["Файл", "Дефект %", "Статус"],
                        interactive=False
                    )
                    batch_plot = gr.Plot(label="Статистика обработки")
                
                batch_summary = gr.Markdown(label="Сводная статистика")
                
                # Обработчик
                process_btn.click(
                    fn=batch_process_folder,
                    inputs=batch_folder,
                    outputs=[batch_results, batch_plot, batch_summary]
                )
            
            # ВКЛАДКА 3: ЕДИНИЧНАЯ ПРОВЕРКА
            with gr.Tab("🔍 Быстрая проверка"):
                gr.Markdown("### Проверка отдельного изображения")
                
                with gr.Row():
                    single_image = gr.Image(
                        type="pil",
                        label="Загрузите изображение для проверки",
                        height=300
                    )
                    
                    single_result = gr.JSON(
                        label="Результат проверки",
                        value={}
                    )
                
                check_btn = gr.Button("🔬 Проверить", variant="primary")
                
                # Примеры
                example_images = []
                if os.path.exists("data/dagm2007/Class1/Test"):
                    test_images = glob.glob("data/dagm2007/Class1/Test/*.PNG")[:3]
                    if test_images:
                        example_images = [[img] for img in test_images]
                
                if example_images:
                    gr.Examples(
                        examples=example_images,
                        inputs=single_image,
                        label="Примеры из датасета"
                    )
                
                # Обработчик
                check_btn.click(
                    fn=lambda img: process_single_image(img) if img else {"status": "error", "message": "Нет изображения"},
                    inputs=single_image,
                    outputs=single_result
                )
        
        # ИНФОРМАЦИЯ
        gr.Markdown("---")
        with gr.Accordion("ℹ️ Информация о системе", open=False):
            gr.Markdown("""
            **Возможности системы:**
            
            1. **Мониторинг в реальном времени** - автоматическая проверка новых файлов в папке
            2. **Пакетная обработка** - обработка всей папки за один раз
            3. **Быстрая проверка** - проверка отдельных изображений
            
            **Для производственного использования:**
            - Настройте камеру для сохранения изображений в папку мониторинга
            - Используйте пакетную обработку для анализа архивных данных
            - Проверяйте подозрительные изделия через быструю проверку
            
            **Формат изображений:** PNG, JPG, JPEG
            **Рекомендуемый размер:** 512x512 пикселей
            """)
    
    return demo

# --- ТОЧКА ВХОДА ---
if __name__ == "__main__":
    print("🏭 Запуск производственного интерфейса контроля качества...")
    print(f"📁 Модель: {MODEL_PATH or 'Не найдена'}")
    print(f"⚙️  Устройство: {DEVICE}")
    
    # Создаем папку для мониторинга
    Path("factory_monitoring").mkdir(exist_ok=True)
    
    # Запускаем интерфейс
    demo = create_factory_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,  
        share=False
    )