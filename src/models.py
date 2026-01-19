"""
models.py - Архитектуры нейронных сетей
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Двойная свертка (Conv -> BN -> ReLU) x2"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        
        # Down path (Encoder)
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # First layer
        self.downs.append(DoubleConv(in_channels, features[0]))
        
        # Remaining down layers
        for i in range(1, len(features)):
            self.downs.append(
                DoubleConv(features[i-1], features[i])
            )
        
        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        
        # Up path (Decoder)
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        
        for i in reversed(range(len(features))):
            self.up_convs.append(
                nn.ConvTranspose2d(
                    features[i] * 2 if i == len(features)-1 else features[i+1],
                    features[i],
                    kernel_size=2,
                    stride=2
                )
            )
            self.ups.append(
                DoubleConv(
                    features[i] * 2 if i == 0 else features[i] * 2,
                    features[i]
                )
            )
        
        # Final convolution
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
    
    def forward(self, x):
        # Down sampling
        skip_connections = []
        
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Reverse skip connections
        skip_connections = skip_connections[::-1]
        
        # Up sampling
        for idx in range(len(self.ups)):
            x = self.up_convs[idx](x)
            
            # Skip connection
            skip_connection = skip_connections[idx]
            
            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:], 
                                 mode='bilinear', align_corners=True)
            
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx](concat_skip)
        
        # Output
        return torch.sigmoid(self.final_conv(x))


class SimpleDefectDetector(nn.Module):
    """
    Упрощенная модель для быстрого прототипирования
    """
    
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, out_channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.encoder(x)
        mask = self.decoder(features)
        return mask


class DefectClassifier(nn.Module):
    """
    Классификатор: есть дефект или нет
    """
    
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        features = self.features(x)
        features = features.view(features.size(0), -1)
        output = self.classifier(features)
        return output


def count_parameters(model):
    """Считает количество параметров модели"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_models():
    """Тестирование моделей"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Тест UNet
    print("🧪 Тестирование моделей...")
    
    # UNet
    unet = UNet(in_channels=3, out_channels=1).to(device)
    test_input = torch.randn(2, 3, 256, 256).to(device)
    unet_output = unet(test_input)
    print(f"UNet:")
    print(f"  Input: {test_input.shape}")
    print(f"  Output: {unet_output.shape}")
    print(f"  Parameters: {count_parameters(unet):,}")
    
    # SimpleDetector
    simple = SimpleDefectDetector().to(device)
    simple_output = simple(test_input)
    print(f"\nSimpleDefectDetector:")
    print(f"  Output: {simple_output.shape}")
    print(f"  Parameters: {count_parameters(simple):,}")
    
    # Classifier
    classifier = DefectClassifier().to(device)
    class_output = classifier(test_input)
    print(f"\nDefectClassifier:")
    print(f"  Output: {class_output.shape}")
    print(f"  Parameters: {count_parameters(classifier):,}")
    
    print("\n Все модели работают корректно!")


if __name__ == "__main__":
    test_models()