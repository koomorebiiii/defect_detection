import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dataset import create_balanced_dataloaders
from src.models import SimpleDefectDetector, UNet
from src.training import evaluate_model

def load_model(model_path, model_type='auto'):
    """Загружает модель из файла"""
    if model_type == 'auto':
        # Пробуем определить по имени
        if 'unet' in model_path.lower():
            model_type = 'unet'
        else:
            model_type = 'simple'
    
    # Создаем модель
    if model_type == 'unet':
        model = UNet(in_channels=3, out_channels=1)
    else:
        model = SimpleDefectDetector(in_channels=3, out_channels=1)
    
    # Загружаем веса
    checkpoint = torch.load(model_path, map_location='cpu')
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"📊 Загружен чекпоинт эпохи {checkpoint.get('epoch', 'unknown')}")
        if 'val_metrics' in checkpoint:
            print(f"📊 Dice на валидации: {checkpoint['val_metrics'].get('dice', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    return model

def test_single_image(model, image_path, img_size=256, device='cpu'):
    """Тестирует модель на одном изображении"""
    from PIL import Image
    import torchvision.transforms as transforms
    
    # Загружаем изображение
    image = Image.open(image_path).convert('RGB')
    
    # Трансформации
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    # Предсказание
    model.eval()
    with torch.no_grad():
        prediction = model(img_tensor).cpu()
    
    # Визуализация
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Исходное изображение
    img_np = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
    img_np = img_np * 0.5 + 0.5
    
    axes[0].imshow(img_np)
    axes[0].set_title("Исходное изображение")
    axes[0].axis('off')
    
    # Предсказание
    pred_np = prediction[0][0].numpy()
    im = axes[1].imshow(pred_np, cmap='viridis', vmin=0, vmax=1)
    axes[1].set_title(f"Вероятность дефекта\nmax={pred_np.max():.3f}, mean={pred_np.mean():.3f}")
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Бинаризованное предсказание
    binary_pred = (pred_np > 0.3).astype(float)
    axes[2].imshow(img_np)
    
    if binary_pred.sum() > 0:
        red_mask = np.zeros((*binary_pred.shape, 3))
        red_mask[..., 0] = binary_pred
        axes[2].imshow(red_mask, alpha=0.5, cmap='Reds')
        defect_percent = binary_pred.sum() / binary_pred.size * 100
        axes[2].set_title(f"Дефект обнаружен\n{binary_pred.sum():.0f} пикселей ({defect_percent:.1f}%)")
    else:
        axes[2].set_title("Дефект не обнаружен")
    
    axes[2].axis('off')
    
    plt.suptitle(f"Результат для {Path(image_path).name}", fontsize=14)
    plt.tight_layout()
    plt.show()
    
    return pred_np, binary_pred

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Тестирование обученной модели')
    parser.add_argument('--model', type=str, required=True,
                       help='Путь к файлу модели (.pth)')
    parser.add_argument('--class', type=int, default=1,
                       help='Номер класса', dest='class_num')
    parser.add_argument('--test-image', type=str, default=None,
                       help='Путь к тестовому изображению')
    parser.add_argument('--device', type=str, default='auto',
                       help='Устройство (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Устройство
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print("=" * 60)
    print("🧪 ТЕСТИРОВАНИЕ ОБУЧЕННОЙ МОДЕЛИ")
    print("=" * 60)
    print(f"📁 Модель: {args.model}")
    print(f"⚙️  Устройство: {device}")
    
    # Загружаем модель
    model = load_model(args.model)
    model = model.to(device)
    model.eval()
    
    # Тест на одном изображении
    if args.test_image:
        print(f"\n🔍 Тестирование на одном изображении: {args.test_image}")
        pred, binary = test_single_image(model, args.test_image, device=device)
    
    # Полное тестирование на датасете
    print(f"\n📊 Полное тестирование на датасете...")
    
    # Загружаем тестовые данные
    _, _, test_loader = create_balanced_dataloaders(
        root_dir="data/dagm2007",
        class_num=args.class_num,
        batch_size=8,
        img_size=256
    )
    
    # Оценка модели
    metrics = evaluate_model(model, test_loader, device, threshold=0.3)
    
    print(f"\n📈 Результаты:")
    print(f"   Средний Dice: {metrics['dice_mean']:.4f}")
    print(f"   Медиана Dice: {metrics['dice_median']:.4f}")
    print(f"   STD Dice: {metrics['dice_std']:.4f}")
    print(f"   Средний F1: {metrics['f1_mean']:.4f}")
    
    # Гистограмма
    plt.figure(figsize=(10, 6))
    plt.hist(metrics['dice_scores'], bins=30, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('Dice коэффициент')
    plt.ylabel('Количество изображений')
    plt.title(f'Распределение Dice коэффициентов\nСреднее: {metrics["dice_mean"]:.4f}')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print("\n" + "=" * 60)
    print("✅ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО!")
    print("=" * 60)

if __name__ == "__main__":
    main()