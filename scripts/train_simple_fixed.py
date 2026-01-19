import argparse
import torch
import sys
import os
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dataset import create_balanced_dataloaders
from src.models import UNet, SimpleDefectDetector
from src.training_fixed import train_model_simple, plot_training_history_simple, evaluate_model_simple


def visualize_predictions_simple(model, dataloader, device, save_dir, num_samples=4):
    """Простая визуализация предсказаний"""
    model.eval()

    batch = next(iter(dataloader))
    images = batch['image'][:num_samples]
    masks = batch['mask'][:num_samples]
    has_defect = batch['has_defect'][:num_samples]
    
    with torch.no_grad():
        predictions = model(images.to(device)).cpu()
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Исходное изображение
        img_np = images[i].numpy().transpose(1, 2, 0)
        img_np = img_np * 0.5 + 0.5  # Денормализация
        
        # Маски
        true_mask = masks[i][0].numpy()
        pred = predictions[i][0].numpy()
        pred_binary = (pred > 0.3).astype(float)
        
        # 1. Изображение
        axes[i, 0].imshow(img_np)
        defect_text = "С дефектом" if has_defect[i] == 1 else "Без дефекта"
        axes[i, 0].set_title(f"{defect_text}")
        axes[i, 0].axis('off')
        
        # 2. Истинная маска
        axes[i, 1].imshow(true_mask, cmap='gray')
        mask_pixels = true_mask.sum()
        axes[i, 1].set_title(f"Истинная маска\n{mask_pixels:.0f} пикс.")
        axes[i, 1].axis('off')
        
        # 3. Предсказание (вероятность)
        im = axes[i, 2].imshow(pred, cmap='viridis', vmin=0, vmax=1)
        axes[i, 2].set_title(f"Предсказание\nmax={pred.max():.3f}")
        axes[i, 2].axis('off')
        plt.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)
        
        # 4. Результат (наложение)
        axes[i, 3].imshow(img_np)
        if pred_binary.sum() > 0:
            red_mask = np.zeros((*pred_binary.shape, 3))
            red_mask[..., 0] = pred_binary
            axes[i, 3].imshow(red_mask, alpha=0.5, cmap='Reds')
            
            # Вычисляем Dice
            if true_mask.sum() > 0:
                intersection = (true_mask * pred_binary).sum()
                dice = (2. * intersection) / (true_mask.sum() + pred_binary.sum() + 1e-6)
                title = f"Dice={dice:.3f}"
            else:
                title = "Ложное срабатывание"
        else:
            title = "Дефект не найден"
        
        defect_pixels = pred_binary.sum()
        defect_percent = defect_pixels / pred_binary.size * 100
        axes[i, 3].set_title(f"{title}\n{defect_pixels:.0f} пикс. ({defect_percent:.1f}%)")
        axes[i, 3].axis('off')
    
    plt.suptitle("Визуализация работы нейросети", fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "predictions.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Визуализация сохранена: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Упрощенное обучение нейросети')
    parser.add_argument('--class', type=int, default=1, 
                       help='Номер класса DAGM (1-10)', dest='class_num')
    parser.add_argument('--epochs', type=int, default=20, help='Количество эпох')
    parser.add_argument('--batch-size', type=int, default=8, help='Размер батча')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--img-size', type=int, default=128, help='Размер изображения')
    parser.add_argument('--model', type=str, default='simple', 
                       choices=['unet', 'simple'], help='Архитектура модели')
    parser.add_argument('--data-dir', type=str, default='data/dagm2007',
                       help='Путь к данным DAGM')
    parser.add_argument('--loss', type=str, default='focal',
                       choices=['bce', 'dice', 'focal', 'combined'],
                       help='Функция потерь')
    
    args = parser.parse_args()
    
    # Определяем устройство
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 70)
    print("🚀 УПРОЩЕННОЕ ОБУЧЕНИЕ НЕЙРОСЕТИ")
    print("=" * 70)
    print(f"📊 Класс: {args.class_num}")
    print(f"🧠 Модель: {args.model}")
    print(f"⚙️  Устройство: {device}")
    print(f"📈 Эпох: {args.epochs}, Batch size: {args.batch_size}")
    print(f"📐 Размер изображения: {args.img_size}")
    print(f"💔 Loss функция: {args.loss}")
    print("=" * 70)
    
    # Создаем папки для результатов
    results_dir = Path(f"results/simple_class{args.class_num}")
    results_dir.mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)
    
    # 1. Загружаем сбалансированные данные
    print("\n📥 Загрузка сбалансированных данных...")
    train_loader, val_loader, test_loader = create_balanced_dataloaders(
        root_dir=args.data_dir,
        class_num=args.class_num,
        batch_size=args.batch_size,
        img_size=args.img_size
    )
    
    # 2. Создаем модель
    print("\n🧠 Создание модели...")
    if args.model == 'unet':
        model = UNet(in_channels=3, out_channels=1)
    else:  # 'simple'
        model = SimpleDefectDetector(in_channels=3, out_channels=1)
    
    print(f"   Архитектура: {model.__class__.__name__}")
    print(f"   Параметров: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. Конфигурация обучения
    config = {
        'device': device,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'loss': args.loss,
        'optimizer': 'adam',
        'scheduler': 'step',  
        'step_size': 5,
        'scheduler_gamma': 0.5,
        'class_num': args.class_num,
        'img_size': args.img_size,
        'early_stopping': True,
        'early_stopping_patience': 8,
        'threshold': 0.3,
        'alpha': 0.25,
        'gamma': 2.0,
    }
    
    # 4. Обучаем модель
    print("\n🎯 Начало обучения...")
    try:
        trained_model, history, best_model_path = train_model_simple(
            model, train_loader, val_loader, config
        )
    except Exception as e:
        print(f"❌ Ошибка при обучении: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 5. Визуализация результатов обучения
    print("\n🎨 Визуализация результатов обучения...")
    plot_training_history_simple(
        history, 
        save_path=results_dir / "training_history.png"
    )
    
    # 6. Оценка на тестовых данных
    print("\n🔍 Оценка на тестовых данных...")
    metrics = evaluate_model_simple(trained_model, test_loader, device, threshold=0.3)
    
    print(f"\n📊 Результаты на тесте:")
    print(f"   Средний Dice: {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f}")
    print(f"   Медиана Dice: {metrics['dice_median']:.4f}")
    print(f"   Средний F1: {metrics['f1_mean']:.4f}")
    
    # 7. Визуализация предсказаний
    print("\n🎨 Визуализация предсказаний...")
    visualize_predictions_simple(
        trained_model, test_loader, device,
        save_dir=results_dir,
        num_samples=4
    )
    
    # 8. Гистограмма Dice коэффициентов
    print("\n📈 Создание гистограммы Dice...")
    plt.figure(figsize=(10, 6))
    plt.hist(metrics['dice_scores'], bins=20, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('Dice коэффициент')
    plt.ylabel('Количество изображений')
    plt.title(f'Распределение Dice коэффициентов\nСреднее: {metrics["dice_mean"]:.4f}')
    plt.grid(True, alpha=0.3)
    
    # Статистика
    dice_scores = metrics['dice_scores']
    stats_text = f"""Статистика Dice:
    Минимум: {np.min(dice_scores):.4f}
    Максимум: {np.max(dice_scores):.4f}
    Среднее: {metrics["dice_mean"]:.4f}
    Медиана: {metrics["dice_median"]:.4f}
    >0.0: {sum(d > 0 for d in dice_scores)}
    >0.1: {sum(d > 0.1 for d in dice_scores)}
    >0.3: {sum(d > 0.3 for d in dice_scores)}
    >0.5: {sum(d > 0.5 for d in dice_scores)}"""
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8))
    
    plt.savefig(results_dir / "dice_distribution.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    # 9. Отчет
    print("\n📋 Создание отчета...")
    report_path = results_dir / "report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("ОТЧЕТ ОБ ОБУЧЕНИИ НЕЙРОСЕТИ\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Класс: {args.class_num}\n")
        f.write(f"Модель: {args.model}\n")
        f.write(f"Loss: {args.loss}\n")
        f.write(f"Устройство: {device}\n")
        f.write(f"Эпохи: {args.epochs}\n")
        f.write(f"Размер изображения: {args.img_size}\n\n")
        
        f.write("РЕЗУЛЬТАТЫ:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Средний Dice: {metrics['dice_mean']:.4f}\n")
        f.write(f"Медиана Dice: {metrics['dice_median']:.4f}\n")
        f.write(f"Средний F1: {metrics['f1_mean']:.4f}\n")
        f.write(f"Изображений с Dice>0.3: {sum(d > 0.3 for d in dice_scores)}/{len(dice_scores)}\n")
        f.write(f"Изображений с Dice>0.5: {sum(d > 0.5 for d in dice_scores)}/{len(dice_scores)}\n\n")
        
        f.write("ЛУЧШАЯ МОДЕЛЬ:\n")
        f.write(f"{best_model_path}\n")
    
    print(f"✅ Отчет сохранен: {report_path}")
    
    print("\n" + "=" * 70)
    print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("=" * 70)
    
    dice_mean = metrics['dice_mean']
    if dice_mean > 0.5:
        print(f"🎉 ОТЛИЧНО! Dice = {dice_mean:.3f} - модель хорошо обнаруживает дефекты!")
    elif dice_mean > 0.3:
        print(f"👍 ХОРОШО! Dice = {dice_mean:.3f} - модель находит некоторые дефекты")
    elif dice_mean > 0.1:
        print(f"⚠️  СРЕДНЕ! Dice = {dice_mean:.3f} - нужна доработка")
    else:
        print(f"❌ ПЛОХО! Dice = {dice_mean:.3f} - модель не находит дефекты")


if __name__ == "__main__":
    main()