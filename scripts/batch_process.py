import argparse
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import os
import sys
import glob
import pandas as pd
from tqdm import tqdm
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Добавляем путь к src
sys.path.append('src')

def load_model(model_path, device):
    """Загружает обученную модель"""
    try:
        from models import SimpleDefectDetector
        
        model = SimpleDefectDetector(in_channels=3, out_channels=1)
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(device)
            model.eval()
            print(f"✅ Модель загружена: {model_path}")
            return model
        else:
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
            
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        raise

def process_single_image(image_path, model, device, img_size=128):
    """Обрабатывает одно изображение"""
    # Трансформации
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    # Загрузка изображения
    image = Image.open(image_path).convert('RGB')
    
    # Предсказание
    with torch.no_grad():
        image_tensor = transform(image).unsqueeze(0).to(device)
        prediction = model(image_tensor).cpu()
    
    # Анализ результатов
    pred_np = prediction[0][0].numpy()
    
    # Пороговое значение
    threshold = 0.3
    binary_mask = (pred_np > threshold).astype(np.float32)
    
    # Статистика
    total_pixels = binary_mask.size
    defect_pixels = binary_mask.sum()
    defect_percentage = (defect_pixels / total_pixels) * 100
    max_prob = pred_np.max()
    
    # Определяем результат
    if defect_pixels > 20 and defect_percentage > 1.0:
        status = "DEFECT"
        decision = "REJECT"
    else:
        status = "OK"
        decision = "ACCEPT"
    
    return {
        "filename": os.path.basename(image_path),
        "filepath": str(image_path),
        "defect_percentage": float(defect_percentage),
        "defect_pixels": int(defect_pixels),
        "max_confidence": float(max_prob),
        "status": status,
        "decision": decision,
        "image_width": image.width,
        "image_height": image.height
    }

def create_summary_plot(results_df, output_dir):
    """Создает график со статистикой"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Распределение статусов
    status_counts = results_df['status'].value_counts()
    axes[0, 0].pie(status_counts.values, labels=status_counts.index, 
                  autopct='%1.1f%%', startangle=90)
    axes[0, 0].set_title('Распределение статусов')
    
    # 2. Гистограмма процента дефектов
    axes[0, 1].hist(results_df['defect_percentage'], bins=30, alpha=0.7, 
                   color='blue', edgecolor='black')
    axes[0, 1].set_xlabel('Процент дефекта (%)')
    axes[0, 1].set_ylabel('Количество изображений')
    axes[0, 1].set_title('Распределение процента дефектов')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Топ 10 изображений с дефектами
    defect_images = results_df[results_df['status'] == 'DEFECT']
    if len(defect_images) > 0:
        top_defects = defect_images.nlargest(10, 'defect_percentage')
        axes[1, 0].barh(range(len(top_defects)), top_defects['defect_percentage'])
        axes[1, 0].set_yticks(range(len(top_defects)))
        axes[1, 0].set_yticklabels(top_defects['filename'].str[:20] + '...')
        axes[1, 0].set_xlabel('Процент дефекта (%)')
        axes[1, 0].set_title('Топ-10 изображений с дефектами')
    
    # 4. Время обработки (заглушка)
    axes[1, 1].text(0.5, 0.5, f"Всего обработано: {len(results_df)}\n"
                    f"С дефектами: {len(defect_images)}\n"
                    f"Без дефектов: {len(results_df) - len(defect_images)}",
                    ha='center', va='center', fontsize=12)
    axes[1, 1].set_title('Сводная статистика')
    axes[1, 1].axis('off')
    
    plt.suptitle('Результаты пакетной обработки', fontsize=16, y=1.02)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'batch_summary.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return plot_path

def main():
    parser = argparse.ArgumentParser(description='Пакетная обработка изображений')
    parser.add_argument('--input', type=str, required=True,
                       help='Путь к папке с изображениями')
    parser.add_argument('--output', type=str, default='results/batch_processing',
                       help='Путь для сохранения результатов')
    parser.add_argument('--model', type=str, default='models/best_model_simple_class1_dice0.7776.pth',
                       help='Путь к модели')
    parser.add_argument('--img-size', type=int, default=128,
                       help='Размер изображения')
    parser.add_argument('--threshold', type=float, default=0.3,
                       help='Порог для бинаризации')
    parser.add_argument('--device', type=str, default='auto',
                       help='Устройство (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Определяем устройство
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print("=" * 70)
    print("🏭 ПАКЕТНАЯ ОБРАБОТКА ИЗОБРАЖЕНИЙ")
    print("=" * 70)
    print(f"📁 Входная папка: {args.input}")
    print(f"📁 Выходная папка: {args.output}")
    print(f"🧠 Модель: {args.model}")
    print(f"⚙️  Устройство: {device}")
    print("=" * 70)
    
    # Создаем выходную папку
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    # Загружаем модель
    print("\n📥 Загрузка модели...")
    model = load_model(args.model, device)
    
    # Находим все изображения
    print(f"\n🔍 Поиск изображений в {args.input}...")
    image_extensions = ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(args.input, ext)))
    
    if not image_files:
        print(f"❌ Изображения не найдены в {args.input}")
        return
    
    print(f"📊 Найдено {len(image_files)} изображений")
    
    # Обрабатываем изображения
    print("\n⚡ Начало обработки...")
    results = []
    
    for image_path in tqdm(image_files, desc="Обработка", unit="изображений"):
        try:
            result = process_single_image(image_path, model, device, args.img_size)
            results.append(result)
        except Exception as e:
            print(f"\n⚠️  Ошибка обработки {image_path}: {e}")
            results.append({
                "filename": os.path.basename(image_path),
                "filepath": str(image_path),
                "defect_percentage": 0.0,
                "defect_pixels": 0,
                "max_confidence": 0.0,
                "status": "ERROR",
                "decision": "ERROR",
                "error": str(e)
            })
    
    # Создаем DataFrame с результатами
    df = pd.DataFrame(results)
    
    # Сохраняем результаты
    print("\n💾 Сохранение результатов...")
    
    # 1. CSV файл
    csv_path = os.path.join(args.output, 'batch_results.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✅ CSV сохранен: {csv_path}")
    
    # 2. JSON файл
    json_path = os.path.join(args.output, 'batch_results.json')
    df.to_json(json_path, orient='records', indent=2, force_ascii=False)
    print(f"✅ JSON сохранен: {json_path}")
    
    # 3. Сводный отчет
    report_path = os.path.join(args.output, 'summary_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("ОТЧЕТ О ПАКЕТНОЙ ОБРАБОТКЕ\n")
        f.write("=" * 70 + "\n\n")
        
        total = len(df)
        ok = len(df[df['status'] == 'OK'])
        defect = len(df[df['status'] == 'DEFECT'])
        error = len(df[df['status'] == 'ERROR'])
        
        f.write(f"📊 СТАТИСТИКА:\n")
        f.write(f"   Всего изображений: {total}\n")
        f.write(f"   Без дефектов (OK): {ok} ({ok/total*100:.1f}%)\n")
        f.write(f"   С дефектами: {defect} ({defect/total*100:.1f}%)\n")
        f.write(f"   Ошибок обработки: {error}\n\n")
        
        if defect > 0:
            f.write(f"📈 ДЕФЕКТЫ:\n")
            avg_defect = df[df['status'] == 'DEFECT']['defect_percentage'].mean()
            max_defect = df[df['status'] == 'DEFECT']['defect_percentage'].max()
            f.write(f"   Средний процент дефекта: {avg_defect:.2f}%\n")
            f.write(f"   Максимальный процент: {max_defect:.2f}%\n")
            
            # Топ 5 дефектных изображений
            top_defects = df[df['status'] == 'DEFECT'].nlargest(5, 'defect_percentage')
            f.write(f"\n   Топ-5 дефектных изображений:\n")
            for idx, row in top_defects.iterrows():
                f.write(f"      {row['filename']}: {row['defect_percentage']:.2f}%\n")
        
        f.write(f"\n📁 ИНФОРМАЦИЯ:\n")
        f.write(f"   Входная папка: {args.input}\n")
        f.write(f"   Модель: {args.model}\n")
        f.write(f"   Дата обработки: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"✅ Отчет сохранен: {report_path}")
    
    # 4. Графики
    plot_path = create_summary_plot(df, args.output)
    print(f"✅ График сохранен: {plot_path}")
    
    # Выводим краткую статистику
    print("\n" + "=" * 70)
    print("✅ ОБРАБОТКА ЗАВЕРШЕНА!")
    print("=" * 70)
    print(f"📊 Итоговая статистика:")
    print(f"   Обработано изображений: {total}")
    print(f"   ✅ Без дефектов: {ok} ({ok/total*100:.1f}%)")
    print(f"   ⚠️  С дефектами: {defect} ({defect/total*100:.1f}%)")
    print(f"   ❌ Ошибок: {error}")
    print(f"\n📁 Результаты сохранены в: {args.output}")
    print("=" * 70)

if __name__ == "__main__":
    main()