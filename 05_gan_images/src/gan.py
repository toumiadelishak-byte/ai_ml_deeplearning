import torch
import torch.nn as nn

class Generator(nn.Module):
    """Générateur DCGAN."""
    def __init__(self, z_dim=100, img_channels=1, features=64):
        super().__init__()
        self.net = nn.Sequential(
            self._block(z_dim,       features*8, 4, 1, 0),
            self._block(features*8,  features*4, 4, 2, 1),
            self._block(features*4,  features*2, 4, 2, 1),
            self._block(features*2,  features,   4, 2, 1),
            nn.ConvTranspose2d(features, img_channels, 4, 2, 1),
            nn.Tanh()
        )
    def _block(self, in_c, out_c, k, s, p):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU())
    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    """Discriminateur DCGAN."""
    def __init__(self, img_channels=1, features=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, features, 4, 2, 1), nn.LeakyReLU(0.2),
            self._block(features,   features*2, 4, 2, 1),
            self._block(features*2, features*4, 4, 2, 1),
            self._block(features*4, features*8, 4, 2, 1),
            nn.Conv2d(features*8, 1, 4, 2, 0), nn.Sigmoid()
        )
    def _block(self, in_c, out_c, k, s, p):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c), nn.LeakyReLU(0.2))
    def forward(self, x):
        return self.net(x)
