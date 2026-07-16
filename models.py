"""
models.py
=========

Alle CNN-Architekturen für die Pet-Classification:

- PetCNN                    einfaches Baseline-CNN (fix, 3 Blöcke)
- PetCNN_Tunable            klassisches CNN mit tunbaren Hyperparametern
- ResidualBlock / PetResNet_Tunable
      CNN mit Skip-Connections (ResNet-Stil)
- InvertedBottleneckBlock / PetInvertedBottleneckCNN
      CNN mit Inverted-Bottleneck-Blöcken (MobileNetV2-Stil):
      1x1 Conv (Expansion) -> 3x3 Depthwise Conv -> 1x1 Conv (Projektion),
      mit Residual-Connection wenn Shape passt.
"""

import torch.nn as nn

# needed for Hyperparameter tuning
def _get_activation(name):
    if name == "gelu":
        return nn.GELU()
    if name == "relu6":
        return nn.ReLU6(inplace=True)
    return nn.ReLU()

# ---------------------------------------------------------------------------
# 1. Baseline CNN (fix, ohne Tuning)
# ---------------------------------------------------------------------------

class PetCNN(nn.Module):
    def __init__(self, num_classes=37, dropout_rate=0.0):
        super(PetCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 224 -> 112
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 112 -> 56
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 56 -> 28
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# 2. Klassisches CNN mit tunbaren Hyperparametern
# ---------------------------------------------------------------------------

class PetCNN_Tunable(nn.Module):
    def __init__(self, num_classes=37, dropout_rate=0.0,
                 pooling_type='max', num_layers=3, base_filters=32,
                 activation='relu'):
        super(PetCNN_Tunable, self).__init__()

        layers = []
        in_channels = 3
        for i in range(num_layers):
            out_channels = base_filters * (2 ** i)
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(_get_activation(activation))
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(_get_activation(activation))
            layers.append(nn.MaxPool2d(2, 2) if pooling_type == 'max' else nn.AvgPool2d(2, 2))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 256),
            layers.append(_get_activation(activation)),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# 3. ResNet mit Skip-Connections
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, activation='relu'):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = _get_activation(activation)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut / Skip Connection
        self.shortcut = nn.Sequential()
        # Falls sich Channels oder Auflösung ändern, muss der Shortcut angepasst werden
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.act(out)
        return out


class PetResNet_Tunable(nn.Module):
    def __init__(self, num_classes=37, dropout_rate=0.0, num_blocks=3, base_filters=32, activation='relu'):
        super(PetResNet_Tunable, self).__init__()

        layers = []
        in_channels = 3

        for i in range(num_blocks):
            out_channels = base_filters * (2 ** i)
            stride = 2 if i > 0 else 1  # erster Block verkleinert nicht, Rest schon
            layers.append(ResidualBlock(in_channels, out_channels, stride=stride, activation=activation))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 256),
            _get_activation(activation),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 4. CNN mit Inverted-Bottleneck-Blöcken (MobileNetV2-Stil)
# ---------------------------------------------------------------------------
#
# Ein "normaler" Bottleneck-Block (z.B. in ResNet-50) komprimiert erst die
# Channels (1x1 Conv runter), rechnet dann in der schmalen Dimension weiter
# und expandiert am Ende wieder (1x1 Conv rauf).
#
# Ein INVERTED Bottleneck macht das Gegenteil: er EXPANDIERT zuerst die
# Channels (1x1 Conv rauf, meist Faktor 4-6), macht dann eine räumliche
# 3x3-Depthwise-Convolution in dieser breiten, aber günstigen Darstellung,
# und komprimiert danach wieder auf die Ziel-Channelzahl (1x1 Conv runter,
# ohne Aktivierung -> "linear bottleneck"). Die eigentliche
# Residual-Connection verbindet die SCHMALEN Ein-/Ausgänge, nicht die
# breite Zwischenrepräsentation - daher "inverted".
#
# Vorteil: Depthwise Convolutions sind sehr günstig (ein Filter pro Channel
# statt voller Channel-Mischung), die teure räumliche Verarbeitung passiert
# aber in der breiten (informationsreicheren) Darstellung. Das ist im Kern
# der MBConv-Block aus MobileNetV2/EfficientNet.

class InvertedBottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_factor=6, stride=1, activation='relu6'):
        super(InvertedBottleneckBlock, self).__init__()
        hidden_dim = in_channels * expansion_factor
        self.use_residual = (stride == 1) and (in_channels == out_channels)

        layers = []

        # 1. Expansion: 1x1 Conv, Channels hochskalieren (nur wenn expansion_factor > 1)
        if expansion_factor != 1:
            layers += [
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                _get_activation(activation),
            ]

        # 2. Depthwise: 3x3 Conv, ein Filter pro Channel (groups=hidden_dim)
        layers += [
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            _get_activation(activation),

            # 3. Projektion: 1x1 Conv zurück auf out_channels, KEINE Aktivierung
            #    (linear bottleneck - laut MobileNetV2-Paper würde eine
            #    nichtlineare Aktivierung hier Information in der schmalen
            #    Darstellung zerstören)
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.block(x)
        return self.block(x)


class PetInvertedBottleneckCNN(nn.Module):
    def __init__(self, num_classes=37, dropout_rate=0.0, base_filters=32,
                 num_blocks=4, expansion_factor=6, activation='relu6'):
        super(PetInvertedBottleneckCNN, self).__init__()

        # Stem: normale Conv, halbiert die Auflösung einmal (224 -> 112)
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_filters, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_filters),
            _get_activation(activation),
        )

        layers = []
        in_channels = base_filters
        for i in range(num_blocks):
            out_channels = base_filters * (2 ** i)
            # jeder Block außer dem ersten halbiert zusätzlich die Auflösung
            stride = 2 if i > 0 else 1
            layers.append(
                InvertedBottleneckBlock(in_channels, out_channels,
                                         expansion_factor=expansion_factor, stride=stride, activation=activation)
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 256),
            _get_activation(activation),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.classifier(x)
        return x
