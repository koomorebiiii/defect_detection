import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import time


class DiceLoss(nn.Module):
    """Dice Loss для бинарной сегментации"""
    
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        
        return 1 - dice


class FocalLoss(nn.Module):
    """Focal Loss для борьбы с дисбалансом классов"""
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred, target):
        bce_loss = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CombinedLoss(nn.Module):
    """Комбинированный Loss: Dice + Focal"""
    
    def __init__(self, dice_weight=0.5, focal_weight=0.5, alpha=0.25, gamma=2.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
    
    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        
        return self.dice_weight * dice + self.focal_weight * focal


def dice_coefficient(pred, target, threshold=0.5, smooth=1e-6):
    """Вычисляет Dice коэффициент"""
    pred_bin = (pred > threshold).float()
    target_bin = target.float()
    
    intersection = (pred_bin * target_bin).sum()
    dice = (2. * intersection + smooth) / (
        pred_bin.sum() + target_bin.sum() + smooth
    )
    
    return dice.item()


def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    """Вычисляет IoU (Jaccard index)"""
    pred_bin = (pred > threshold).float()
    target_bin = target.float()
    
    intersection = (pred_bin * target_bin).sum()
    union = pred_bin.sum() + target_bin.sum() - intersection
    
    return (intersection + smooth) / (union + smooth)


def precision_recall_f1(pred, target, threshold=0.5, smooth=1e-6):
    """Вычисляет Precision, Recall, F1-score"""
    pred_bin = (pred > threshold).float()
    target_bin = target.float()
    
    tp = (pred_bin * target_bin).sum()
    fp = (pred_bin * (1 - target_bin)).sum()
    fn = ((1 - pred_bin) * target_bin).sum()
    
    precision = tp / (tp + fp + smooth)
    recall = tp / (tp + fn + smooth)
    f1 = 2 * precision * recall / (precision + recall + smooth)
    
    return precision.item(), recall.item(), f1.item()


def train_epoch_simple(model, dataloader, criterion, optimizer, device):
    """Упрощенная версия train_epoch"""
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    
    for batch in tqdm(dataloader, desc="Тренировка", leave=False):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        dice = dice_coefficient(outputs, masks)
        
        running_loss += loss.item()
        running_dice += dice
    
    # Average metrics
    epoch_loss = running_loss / len(dataloader)
    epoch_dice = running_dice / len(dataloader)
    
    return epoch_loss, epoch_dice


def validate_simple(model, dataloader, criterion, device, threshold=0.5):
    """Упрощенная валидация"""
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_f1 = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Валидация", leave=False):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            dice = dice_coefficient(outputs, masks, threshold)
            _, _, f1 = precision_recall_f1(outputs, masks, threshold)
            
            running_loss += loss.item()
            running_dice += dice
            running_f1 += f1
    
    # Average metrics
    val_loss = running_loss / len(dataloader)
    val_dice = running_dice / len(dataloader)
    val_f1 = running_f1 / len(dataloader)
    
    return {
        'loss': val_loss,
        'dice': val_dice,
        'f1': val_f1
    }


def train_model_simple(model, train_loader, val_loader, config):
    """
    Упрощенный цикл обучения модели без сложных scheduler
    
    Args:
        model: модель для обучения
        train_loader: DataLoader для тренировки
        val_loader: DataLoader для валидации
        config: словарь с параметрами обучения
    
    Returns:
        model: обученная модель
        history: словарь с историей обучения
        best_model_path: путь к лучшей модели
    """
    print("🚀 Начало обучения (упрощенная версия)...")
    print(f"   Устройство: {config['device']}")
    print(f"   Эпох: {config['epochs']}")
    print(f"   Batch size: {config['batch_size']}")
    print(f"   Learning rate: {config['lr']}")
    
    device = config['device']
    model = model.to(device)
    
    # Loss function
    if config['loss'] == 'bce':
        criterion = nn.BCELoss()
    elif config['loss'] == 'dice':
        criterion = DiceLoss()
    elif config['loss'] == 'focal':
        criterion = FocalLoss(alpha=config.get('alpha', 0.25), gamma=config.get('gamma', 2.0))
    elif config['loss'] == 'combined':
        criterion = CombinedLoss(
            dice_weight=config.get('dice_weight', 0.5),
            focal_weight=config.get('focal_weight', 0.5),
            alpha=config.get('alpha', 0.25),
            gamma=config.get('gamma', 2.0)
        )
    else:
        raise ValueError(f"Unknown loss: {config['loss']}")
    
    # Optimizer
    if config['optimizer'] == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=config['lr'], 
                              weight_decay=config.get('weight_decay', 0))
    elif config['optimizer'] == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=config['lr'],
                               weight_decay=config.get('weight_decay', 1e-4))
    elif config['optimizer'] == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=config['lr'], 
                            momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown optimizer: {config['optimizer']}")
    
    # Простой StepLR scheduler вместо Plateau
    scheduler = None
    if config.get('scheduler') == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=config.get('step_size', 10),
            gamma=config.get('scheduler_gamma', 0.1)
        )
    elif config.get('scheduler') == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=config['epochs']
        )
    
    # History
    history = {
        'train_loss': [], 'train_dice': [],
        'val_loss': [], 'val_dice': [], 'val_f1': [],
        'learning_rates': []
    }
    
    # Best model tracking
    best_dice = 0.0
    best_model_path = None
    
    # Training loop
    for epoch in range(config['epochs']):
        print(f"\n{'='*60}")
        print(f"Эпоха {epoch+1}/{config['epochs']}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Train
        start_time = time.time()
        train_loss, train_dice = train_epoch_simple(
            model, train_loader, criterion, optimizer, device
        )
        train_time = time.time() - start_time
        
        # Validate
        val_metrics = validate_simple(
            model, val_loader, criterion, device,
            threshold=config.get('threshold', 0.3)
        )
        
        # Step scheduler
        if scheduler is not None:
            scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice'])
        history['val_f1'].append(val_metrics['f1'])
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        # Print metrics
        print(f"⏱️  Время тренировки: {train_time:.1f}с")
        print(f"📊 Train - Loss: {train_loss:.4f}, Dice: {train_dice:.4f}")
        print(f"📊 Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice']:.4f}, F1: {val_metrics['f1']:.4f}")
        
        # Save best model
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            
            # Create models directory if not exists
            Path("models").mkdir(exist_ok=True)
            
            # Save model
            best_model_path = f"models/best_model_simple_class{config.get('class_num', 1)}_dice{best_dice:.4f}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_metrics['dice'],
                'val_loss': val_metrics['loss'],
                'train_loss': train_loss,
                'config': config
            }, best_model_path)
            
            print(f"💾 Сохранена лучшая модель (Dice: {best_dice:.4f})")
        
        # Simple early stopping
        if config.get('early_stopping', False):
            patience = config.get('early_stopping_patience', 10)
            if epoch > patience:
                recent_dice = history['val_dice'][-patience:]
                if val_metrics['dice'] <= max(recent_dice):
                    print("🛑 Early stopping triggered!")
                    break
    
    print(f"\n{'='*60}")
    print(f"✅ Обучение завершено!")
    print(f"🎯 Лучший Dice на валидации: {best_dice:.4f}")
    print(f"💾 Лучшая модель сохранена: {best_model_path}")
    
    # Save final model
    final_model_path = f"models/final_model_simple_class{config.get('class_num', 1)}.pth"
    torch.save(model.state_dict(), final_model_path)
    print(f"💾 Финальная модель сохранена: {final_model_path}")
    
    return model, history, best_model_path


def plot_training_history_simple(history, save_path=None):
    """
    Визуализация истории обучения (упрощенная)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(history['val_loss'], 'r-', label='Val', linewidth=2)
    axes[0, 0].set_xlabel('Эпоха')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Функция потерь')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Dice coefficient
    axes[0, 1].plot(history['train_dice'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(history['val_dice'], 'r-', label='Val', linewidth=2)
    axes[0, 1].set_xlabel('Эпоха')
    axes[0, 1].set_ylabel('Dice')
    axes[0, 1].set_title('Dice коэффициент')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim([0, 1])
    
    # Learning rate
    axes[1, 0].plot(history['learning_rates'], 'g-', linewidth=2)
    axes[1, 0].set_xlabel('Эпоха')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Динамика learning rate')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Best epoch marker
    best_epoch = np.argmax(history['val_dice'])
    axes[1, 1].plot(history['val_dice'], 'r-', linewidth=2)
    axes[1, 1].plot(best_epoch, history['val_dice'][best_epoch], 
                   'g*', markersize=15, label=f'Best: {history["val_dice"][best_epoch]:.3f}')
    axes[1, 1].set_xlabel('Эпоха')
    axes[1, 1].set_ylabel('Dice')
    axes[1, 1].set_title(f'Лучшая эпоха: {best_epoch+1}')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim([0, 1])
    
    plt.suptitle('Графики обучения нейросети', fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Графики сохранены: {save_path}")
    
    plt.show()


def evaluate_model_simple(model, test_loader, device, threshold=0.3):
    """
    Упрощенная оценка модели на тестовых данных
    """
    model.eval()
    
    all_dice = []
    all_f1 = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Тестирование"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            has_defect = batch['has_defect']
            
            outputs = model(images)
            
            # Метрики для каждого изображения в батче
            for i in range(len(images)):
                pred = outputs[i:i+1]
                mask = masks[i:i+1]
                
                dice = dice_coefficient(pred, mask, threshold)
                _, _, f1 = precision_recall_f1(pred, mask, threshold)
                
                all_dice.append(dice)
                all_f1.append(f1)
    
    # Статистика
    metrics = {
        'dice_mean': np.mean(all_dice),
        'dice_std': np.std(all_dice),
        'dice_median': np.median(all_dice),
        'f1_mean': np.mean(all_f1),
        'dice_scores': all_dice,
        'f1_scores': all_f1
    }
    
    return metrics


if __name__ == "__main__":
    # Тестирование функций
    print("🧪 Тестирование training_fixed модуля...")
    
    # Создаем тестовую модель
    from src.models import SimpleDefectDetector
    
    model = SimpleDefectDetector()
    print(f"✅ Модуль training_fixed готов к работе!")