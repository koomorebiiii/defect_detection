import os
import numpy as np
from PIL import Image
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import cv2
import matplotlib.pyplot as plt
import random


class DAGMDatasetAdapted(Dataset):
    """
    Dataset для вашей структуры DAGM:
    Class1/Test/*.PNG (изображения)
    Class1/Test/Label/*_label.PNG (маски)
    Class1/Train/*.PNG (изображения без масок)
    """
    
    def __init__(self, root_dir, class_num=1, split='train', 
                 transform=None, target_transform=None,
                 img_size=256, balance_classes=False):
        """
        Args:
            root_dir: путь к папке dagm2007
            class_num: номер класса (1-10)
            split: 'train', 'val', 'test', 'all'
            transform: трансформации для изображений
            target_transform: трансформации для масок
            img_size: размер изображения на выходе
            balance_classes: балансировать классы (брать равное количество)
        """
        self.root_dir = Path(root_dir)
        self.class_num = class_num
        self.split = split
        self.img_size = img_size
        self.balance_classes = balance_classes
        
        # Путь к классу
        class_dir = self.root_dir / f"Class{class_num}"
        
        if not class_dir.exists():
            # Пробуем с маленькой буквой
            class_dir = self.root_dir / f"class{class_num}"
            if not class_dir.exists():
                raise FileNotFoundError(f"Класс {class_num} не найден в {self.root_dir}")
        
        # Определяем папки
        if split == 'train':
            images_dir = class_dir / "Train"
            labels_dir = None  # В Train нет Label папки
        else:  # test
            images_dir = class_dir / "Test"
            labels_dir = class_dir / "Test" / "Label"
        
        # Собираем все изображения
        image_files = []
        for ext in ['*.PNG', '*.png']:
            image_files.extend(sorted(images_dir.glob(ext)))
        
        # Разделяем на изображения с дефектами и без
        defect_images = []  # Изображения с дефектами
        defect_masks = []   # Соответствующие маски
        normal_images = []  # Изображения без дефектов
        normal_masks = []   # Пустые маски для них
        
        for img_path in image_files:
            if labels_dir and labels_dir.exists():
                # Проверяем есть ли маска для этого изображения
                mask_name = img_path.stem + '_label' + img_path.suffix
                mask_path = labels_dir / mask_name
                
                if mask_path.exists():
                    # Изображение с дефектом
                    defect_images.append(img_path)
                    defect_masks.append(mask_path)
                else:
                    # Изображение без дефекта
                    normal_images.append(img_path)
                    normal_masks.append(None)
            else:
                # Для Train (нет масок) - считаем все нормальными
                normal_images.append(img_path)
                normal_masks.append(None)
        
        print(f"📁 Класс {class_num} ({split}):")
        print(f"   Всего изображений: {len(image_files)}")
        print(f"   С дефектами: {len(defect_images)}")
        print(f"   Без дефектов: {len(normal_images)}")
        
        # Балансировка классов если нужно
        if balance_classes and len(defect_images) > 0:
            # Берем минимум из количества дефектных и нормальных
            min_count = min(len(defect_images), len(normal_images))
            
            # Случайно выбираем равное количество
            if len(normal_images) > min_count:
                normal_indices = random.sample(range(len(normal_images)), min_count)
                normal_images = [normal_images[i] for i in normal_indices]
                normal_masks = [normal_masks[i] for i in normal_indices]
            
            # Берем все дефектные (их обычно меньше)
            if len(defect_images) > min_count:
                defect_indices = random.sample(range(len(defect_images)), min_count)
                defect_images = [defect_images[i] for i in defect_indices]
                defect_masks = [defect_masks[i] for i in defect_indices]
            
            print(f"   После балансировки:")
            print(f"   С дефектами: {len(defect_images)}")
            print(f"   Без дефектов: {len(normal_images)}")
        
        # Объединяем все
        self.images = defect_images + normal_images
        self.masks = defect_masks + normal_masks
        self.labels = [1] * len(defect_images) + [0] * len(normal_images)  # 1=дефект, 0=норма
        
        # Перемешиваем
        if split == 'train':
            combined = list(zip(self.images, self.masks, self.labels))
            random.shuffle(combined)
            self.images, self.masks, self.labels = zip(*combined)
            self.images = list(self.images)
            self.masks = list(self.masks)
            self.labels = list(self.labels)
        
        # Трансформации по умолчанию
        if transform is None:
            if split == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize((img_size, img_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((img_size, img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
                ])
        else:
            self.transform = transform
            
        if target_transform is None:
            self.target_transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ])
        else:
            self.target_transform = target_transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        has_defect = self.labels[idx]
        
        # Загрузка изображения
        image = Image.open(img_path).convert('RGB')
        image_tensor = self.transform(image)
        
        # Загрузка или создание маски
        if mask_path and Path(mask_path).exists():
            mask = Image.open(mask_path).convert('L')
            mask_np = np.array(mask)
            
            # Бинаризуем маску
            if mask_np.max() > 0:
                mask_np = mask_np.astype(np.float32) / 255.0
                mask_np = (mask_np > 0.5).astype(np.float32)
            else:
                mask_np = np.zeros_like(mask_np, dtype=np.float32)
            
            mask = Image.fromarray((mask_np * 255).astype(np.uint8))
            mask_tensor = self.target_transform(mask)
            mask_tensor = (mask_tensor > 0.5).float()
        else:
            # Создаем пустую маску (все нули)
            mask_tensor = torch.zeros((1, self.img_size, self.img_size))
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'label': torch.tensor(has_defect, dtype=torch.long),
            'has_defect': has_defect,
            'image_path': str(img_path)
        }


def create_balanced_dataloaders(root_dir, class_num=1, batch_size=8, img_size=256):
    """
    Создает сбалансированные DataLoader'ы
    """
    print(f"📥 Загрузка данных класса {class_num} (с балансировкой)...")
    
    # Создаем полный датасет с балансировкой
    full_dataset = DAGMDatasetAdapted(
        root_dir=root_dir,
        class_num=class_num,
        split='test',  
        img_size=img_size,
        balance_classes=True  
    )
    
    # Разделяем на train/val/test
    total = len(full_dataset)
    indices = list(range(total))
    random.shuffle(indices)
    
    train_size = int(total * 0.7)   # 70% для тренировки
    val_size = int(total * 0.15)    # 15% для валидации
    test_size = total - train_size - val_size  # 15% для теста
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Создаем подмножества
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    # Создаем DataLoader'ы
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Статистика
    print(f"📊 Итоговая статистика:")
    print(f"   Всего изображений: {total}")
    
    # Подсчет дефектов в подмножествах
    def count_defects(dataset):
        defects = 0
        total = 0
        for i in range(len(dataset)):
            sample = dataset[i]
            if isinstance(sample, dict):
                defects += sample['has_defect']
            else:  # Subset
                original_idx = dataset.indices[i]
                defects += full_dataset.labels[original_idx]
            total += 1
        return defects, total
    
    train_defects, train_total = count_defects(train_dataset)
    val_defects, val_total = count_defects(val_dataset)
    test_defects, test_total = count_defects(test_dataset)
    
    print(f"   Train: {train_total} (дефектов: {train_defects}, {train_defects/train_total*100:.1f}%)")
    print(f"   Val:   {val_total} (дефектов: {val_defects}, {val_defects/val_total*100:.1f}%)")
    print(f"   Test:  {test_total} (дефектов: {test_defects}, {test_defects/test_total*100:.1f}%)")
    
    # Показываем пример
    print("\n🔍 Пример данных:")
    if len(train_dataset) > 0:
        sample = train_dataset[0] if not isinstance(train_dataset, Subset) else full_dataset[train_indices[0]]
        print(f"   Изображение: {sample['image'].shape}")
        print(f"   Маска: {sample['mask'].shape}")
        print(f"   Дефект: {'ЕСТЬ' if sample['has_defect'] == 1 else 'НЕТ'}")
        print(f"   Путь: {Path(sample['image_path']).name}")
    
    return train_loader, val_loader, test_loader


def visualize_dataset_samples(dataset, num_samples=4, save_path=None):
    """
    Визуализация примеров из датасета
    """
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        sample = dataset[i]
        
        # Денормализуем изображение
        img_np = sample['image'].permute(1, 2, 0).numpy()
        img_np = img_np * 0.5 + 0.5  # Денормализация
        img_np = np.clip(img_np, 0, 1)
        
        # Маска
        mask_np = sample['mask'][0].numpy()
        
        # Имя файла
        img_name = Path(sample['image_path']).name
        
        # 1. Исходное изображение
        axes[i, 0].imshow(img_np)
        has_defect = "ЕСТЬ" if sample['has_defect'] == 1 else "НЕТ"
        axes[i, 0].set_title(f"Изображение\n{img_name}\nДефект: {has_defect}")
        axes[i, 0].axis('off')
        
        # 2. Маска дефекта
        axes[i, 1].imshow(mask_np, cmap='gray')
        mask_sum = mask_np.sum()
        axes[i, 1].set_title(f"Маска дефекта\nПикселей: {mask_sum:.0f}")
        axes[i, 1].axis('off')
        
        # 3. Наложение
        axes[i, 2].imshow(img_np)
        
        # Создаем красную маску для дефектов
        if mask_np.max() > 0:
            mask_rgb = np.zeros((*mask_np.shape, 3))
            mask_rgb[..., 0] = mask_np  # Красный канал
            axes[i, 2].imshow(mask_rgb, alpha=0.5, cmap='Reds')
        
        axes[i, 2].set_title("Результат\n(красный = дефект)")
        axes[i, 2].axis('off')
    
    plt.suptitle(f"DAGM 2007 - Класс {dataset.class_num if hasattr(dataset, 'class_num') else '?'}", 
                 fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Примеры сохранены: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Тестирование
    print("🧪 Тестирование адаптированного датасета...")
    
    # Создаем папку для результатов
    Path("results/data_examples").mkdir(parents=True, exist_ok=True)
    
    try:

        dataset = DAGMDatasetAdapted(
            root_dir="data/dagm2007",
            class_num=1,
            split='test',
            img_size=256,
            balance_classes=True
        )
        
        print(f"✅ Dataset создан успешно!")
        print(f"   Всего изображений: {len(dataset)}")
        print(f"   С дефектами: {sum(dataset.labels)}")
        print(f"   Без дефектов: {len(dataset.labels) - sum(dataset.labels)}")
        
        # Визуализация
        visualize_dataset_samples(
            dataset, 
            num_samples=4,
            save_path="results/data_examples/balanced_samples.png"
        )
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()