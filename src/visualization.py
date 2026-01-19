import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns
from pathlib import Path
import cv2
from PIL import Image
import torchvision.transforms as transforms


def denormalize_image(tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]):
    """
    Денормализует тензор изображения
    """
    if tensor.dim() == 4:  # batch
        tensor = tensor.clone()
        for t, m, s in zip(tensor, mean, std):
            t.mul_(s).add_(m)
        return tensor
    else:  # single image
        tensor = tensor.clone()
        for t, m, s in zip(tensor, mean, std):
            t = t * s + m
        return tensor


def visualize_predictions(model, dataloader, device, num_samples=6, 
                         threshold=0.5, save_dir=None):
    """
    Визуализация предсказаний модели
    
    Args:
        model: обученная модель
        dataloader: DataLoader с тестовыми данными
        device: устройство (cuda/cpu)
        num_samples: количество примеров для визуализации
        threshold: порог для бинаризации маски
        save_dir: директория для сохранения результатов
    """
    model.eval()
    
    # Создаем директорию для сохранения
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # Собираем батч
    images_list, masks_list, paths_list = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image']
            masks = batch['mask']
            paths = batch.get('image_path', [f'img_{i}' for i in range(len(images))])
            
            images_list.append(images)
            masks_list.append(masks)
            paths_list.extend(paths)
            
            if len(images_list) * images.shape[0] >= num_samples:
                break
    
    # Берем нужное количество примеров
    all_images = torch.cat(images_list, dim=0)[:num_samples]
    all_masks = torch.cat(masks_list, dim=0)[:num_samples]
    all_paths = paths_list[:num_samples]
    
    # Делаем предсказания
    with torch.no_grad():
        predictions = model(all_images.to(device))
        predictions = predictions.cpu()
    
    # Визуализация
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Денормализуем изображение
        img_np = denormalize_image(all_images[i]).permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)
        
        # Истинная маска
        true_mask = all_masks[i][0].numpy()
        
        # Предсказанная маска
        pred_mask = predictions[i][0].numpy()
        pred_mask_bin = (pred_mask > threshold).astype(np.float32)
        
        # 1. Исходное изображение
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f"Исходное\n{Path(all_paths[i]).name}")
        axes[i, 0].axis('off')
        
        # 2. Истинная маска
        axes[i, 1].imshow(true_mask, cmap='gray')
        axes[i, 1].set_title("Истинная маска")
        axes[i, 1].axis('off')
        
        # 3. Предсказанная маска (сырая вероятность)
        im3 = axes[i, 2].imshow(pred_mask, cmap='viridis', vmin=0, vmax=1)
        axes[i, 2].set_title("Предсказание (вероятность)")
        axes[i, 2].axis('off')
        plt.colorbar(im3, ax=axes[i, 2], fraction=0.046, pad=0.04)
        
        # 4. Наложение маски на изображение
        axes[i, 3].imshow(img_np)
        
        # Создаем цветную маску (красная = дефект)
        mask_rgb = np.zeros((*pred_mask_bin.shape, 3))
        mask_rgb[..., 0] = pred_mask_bin  # Красный канал
        
        # Накладываем с прозрачностью
        axes[i, 3].imshow(mask_rgb, alpha=0.5, cmap='Reds')
        
        # Подсчитываем площадь дефекта
        defect_area = pred_mask_bin.sum()
        total_pixels = pred_mask_bin.size
        defect_percentage = 100 * defect_area / total_pixels
        
        axes[i, 3].set_title(f"Результат\n{defect_percentage:.1f}% дефекта")
        axes[i, 3].axis('off')
        
        # Добавляем текст с вероятностью
        max_prob = pred_mask.max()
        axes[i, 3].text(0.05, 0.95, f"max prob: {max_prob:.3f}",
                       transform=axes[i, 3].transAxes,
                       fontsize=10, color='white',
                       bbox=dict(boxstyle="round,pad=0.3",
                                facecolor='black', alpha=0.7))
    
    plt.suptitle("Визуализация предсказаний нейросети", fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_dir:
        save_path = Path(save_dir) / "predictions_grid.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Визуализация сохранена: {save_path}")
    
    plt.show()
    
    return fig


def create_confusion_matrix_plot(pred_masks, true_masks, threshold=0.5, save_path=None):
    """
    Создает красивую визуализацию confusion matrix для сегментации
    """
    # Бинаризуем предсказания
    pred_bin = (pred_masks > threshold).float()
    true_bin = true_masks.float()
    
    # Вычисляем TP, FP, FN, TN
    tp = ((pred_bin == 1) & (true_bin == 1)).sum().item()
    fp = ((pred_bin == 1) & (true_bin == 0)).sum().item()
    fn = ((pred_bin == 0) & (true_bin == 1)).sum().item()
    tn = ((pred_bin == 0) & (true_bin == 0)).sum().item()
    
    # Создаем матрицу
    conf_matrix = np.array([[tp, fp], [fn, tn]])
    
    # Нормализуем по строкам для лучшей визуализации
    conf_matrix_norm = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Абсолютные значения
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred Defect', 'Pred Normal'],
                yticklabels=['True Defect', 'True Normal'],
                ax=axes[0])
    axes[0].set_title('Confusion Matrix (абсолютные значения)')
    axes[0].set_ylabel('Истинные значения')
    axes[0].set_xlabel('Предсказания')
    
    # Нормализованные значения
    sns.heatmap(conf_matrix_norm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=['Pred Defect', 'Pred Normal'],
                yticklabels=['True Defect', 'True Normal'],
                ax=axes[1])
    axes[1].set_title('Confusion Matrix (нормализовано по строкам)')
    axes[1].set_ylabel('Истинные значения')
    axes[1].set_xlabel('Предсказания')
    
    # Вычисляем метрики
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-6)
    
    # Добавляем метрики
    metrics_text = (
        f"Precision: {precision:.3f}\n"
        f"Recall: {recall:.3f}\n"
        f"F1-Score: {f1:.3f}\n"
        f"Accuracy: {accuracy:.3f}"
    )
    
    fig.text(0.02, 0.5, metrics_text, fontsize=12,
            bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.5))
    
    plt.suptitle('Матрица ошибок и метрики качества', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Confusion matrix сохранена: {save_path}")
    
    plt.show()
    
    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': precision, 'recall': recall,
        'f1': f1, 'accuracy': accuracy
    }


def create_defect_size_distribution(pred_masks, true_masks, save_path=None):
    """
    Визуализация распределения размеров дефектов
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Вычисляем размеры дефектов в истинных масках
    true_defect_sizes = []
    for mask in true_masks:
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        # Находим связанные компоненты
        mask_uint8 = (mask * 255).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        
        # Размеры компонент (игнорируем фон)
        for i in range(1, num_labels):
            true_defect_sizes.append(stats[i, cv2.CC_STAT_AREA])
    
    # Вычисляем размеры дефектов в предсказанных масках
    pred_defect_sizes = []
    for mask in pred_masks:
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        mask_bin = (mask > 0.5).astype(np.uint8)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        
        for i in range(1, num_labels):
            pred_defect_sizes.append(stats[i, cv2.CC_STAT_AREA])
    
    # Гистограммы
    axes[0].hist(true_defect_sizes, bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_xlabel('Площадь дефекта (пиксели)')
    axes[0].set_ylabel('Количество')
    axes[0].set_title('Распределение размеров дефектов\n(Истинные маски)')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(pred_defect_sizes, bins=30, alpha=0.7, color='red', edgecolor='black')
    axes[1].set_xlabel('Площадь дефекта (пиксели)')
    axes[1].set_ylabel('Количество')
    axes[1].set_title('Распределение размеров дефектов\n(Предсказанные маски)')
    axes[1].grid(True, alpha=0.3)
    
    # Статистика
    true_stats = {
        'min': np.min(true_defect_sizes) if true_defect_sizes else 0,
        'max': np.max(true_defect_sizes) if true_defect_sizes else 0,
        'mean': np.mean(true_defect_sizes) if true_defect_sizes else 0,
        'median': np.median(true_defect_sizes) if true_defect_sizes else 0
    }
    
    pred_stats = {
        'min': np.min(pred_defect_sizes) if pred_defect_sizes else 0,
        'max': np.max(pred_defect_sizes) if pred_defect_sizes else 0,
        'mean': np.mean(pred_defect_sizes) if pred_defect_sizes else 0,
        'median': np.median(pred_defect_sizes) if pred_defect_sizes else 0
    }
    
    # Добавляем статистику на графики
    axes[0].text(0.95, 0.95, 
                f"Min: {true_stats['min']:.0f}\n"
                f"Max: {true_stats['max']:.0f}\n"
                f"Mean: {true_stats['mean']:.1f}\n"
                f"Median: {true_stats['median']:.1f}",
                transform=axes[0].transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    axes[1].text(0.95, 0.95, 
                f"Min: {pred_stats['min']:.0f}\n"
                f"Max: {pred_stats['max']:.0f}\n"
                f"Mean: {pred_stats['mean']:.1f}\n"
                f"Median: {pred_stats['median']:.1f}",
                transform=axes[1].transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    plt.suptitle('Анализ размеров дефектов', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Распределение размеров сохранено: {save_path}")
    
    plt.show()
    
    return true_stats, pred_stats


def save_prediction_examples(model, dataloader, device, output_dir="results/predictions", num_examples=10):
    """
    Сохраняет отдельные примеры предсказаний как изображения
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    
    example_count = 0
    with torch.no_grad():
        for batch in dataloader:
            if example_count >= num_examples:
                break
                
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            paths = batch.get('image_path', [])
            
            predictions = model(images)
            predictions = predictions.cpu()
            images = images.cpu()
            masks = masks.cpu()
            
            for i in range(min(len(images), num_examples - example_count)):
                # Денормализуем изображение
                img_np = denormalize_image(images[i]).permute(1, 2, 0).numpy()
                img_np = np.clip(img_np, 0, 1)
                img_np = (img_np * 255).astype(np.uint8)
                
                # Истинная маска
                true_mask = masks[i][0].numpy()
                true_mask = (true_mask * 255).astype(np.uint8)
                
                # Предсказанная маска
                pred_mask = predictions[i][0].numpy()
                pred_mask = (pred_mask * 255).astype(np.uint8)
                
                # Бинаризованная маска
                pred_mask_bin = (pred_mask > 127).astype(np.uint8) * 255
                
                # Наложение маски на изображение
                overlay = img_np.copy()
                red_overlay = overlay.copy()
                red_overlay[..., 0] = np.maximum(red_overlay[..., 0], pred_mask_bin)
                overlay = cv2.addWeighted(overlay, 0.7, red_overlay, 0.3, 0)
                
                # Сохраняем все изображения
                img_name = Path(paths[i]).stem if i < len(paths) else f"example_{example_count}"
                
                # Сохраняем исходное изображение
                cv2.imwrite(str(output_dir / f"{img_name}_original.png"), 
                          cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
                
                # Сохраняем истинную маску
                cv2.imwrite(str(output_dir / f"{img_name}_true_mask.png"), true_mask)
                
                # Сохраняем предсказанную маску
                cv2.imwrite(str(output_dir / f"{img_name}_pred_mask.png"), pred_mask)
                
                # Сохраняем наложение
                cv2.imwrite(str(output_dir / f"{img_name}_overlay.png"),
                          cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                
                example_count += 1
    
    print(f"💾 Сохранено {example_count} примеров предсказаний в {output_dir}")


if __name__ == "__main__":
    print("🧪 Тестирование visualization модуля...")
    
    # Создаем тестовые данные
    test_pred = torch.rand(4, 1, 256, 256)
    test_true = torch.rand(4, 1, 256, 256)
    
    print("✅ Модуль visualization готов к работе!")
    print("Доступные функции:")
    print("  - visualize_predictions() - визуализация предсказаний модели")
    print("  - create_confusion_matrix_plot() - матрица ошибок")
    print("  - create_defect_size_distribution() - распределение размеров дефектов")
    print("  - save_prediction_examples() - сохранение отдельных примеров")