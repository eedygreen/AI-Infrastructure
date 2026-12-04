"""
cgan.py
-------
Defines Generator and Discriminator architectures for Conditional GAN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class LegacyGenerator(nn.Module):
    def __init__(
        self,
        z_dim=100, 
        num_classes=10, 
        img_shape=(1, 28, 28)
    ):
        super().__init__()
        self.z_dim = z_dim
        self.img_shape = img_shape
        self.label_emb = nn.Embedding(num_classes, num_classes)
        
        self.model = nn.Sequential(
            nn.Linear(z_dim + num_classes, 128),
            nn.ReLU(True),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, int(np.prod(img_shape))),
            nn.Tanh()
        )
        
    def forward(self, noise, labels):
        x = torch.cat((noise, self.label_emb(labels)), dim=1)
        img = self.model(x)
        return img.view(img.size(0), *self.img_shape)


class LegacyDiscriminator(nn.Module):
    def __init__(self, num_classes=10, img_shape=(1, 28, 28)):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        
        self.model = nn.Sequential(
            nn.Linear(num_classes + int(np.prod(img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img, labels):
        x = torch.cat((img.view(img.size(0), -1), self.label_emb(labels)), dim=1)
        validity = self.model(x)
        return validity


# ---------------------------------------------------------------------------
# Generator / Discriminator: the collapse-resistant cGAN. These are the classes the
# notebooks and checkpoints (cgan_generator_*.pt) use. The original architecture is kept
# above as LegacyGenerator / LegacyDiscriminator (checkpoints cgan_legacy_*_epoch*.pt).
#
# The original Generator learned to shrink its noise weights and grow its label
# embedding until the noise was ignored (one image per digit). The classes below:
#   * use a fixed one-hot label, so the label signal cannot grow through a learnable embedding
#   * re-inject the noise at every hidden layer, so it cannot be dropped in layer 1
#   * give the discriminator a within-class diversity statistic, so repeated images are detectable
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    def __init__(self, z_dim=100, num_classes=10, img_shape=(1, 28, 28)):
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.img_shape = img_shape

        self.fc1 = nn.Sequential(nn.Linear(z_dim + num_classes, 128), nn.ReLU(True))
        self.fc2 = nn.Sequential(nn.Linear(128 + z_dim, 256), nn.BatchNorm1d(256), nn.ReLU(True))
        self.fc3 = nn.Sequential(nn.Linear(256 + z_dim, 512), nn.BatchNorm1d(512), nn.ReLU(True))
        self.out = nn.Sequential(nn.Linear(512, int(np.prod(img_shape))), nn.Tanh())

    def forward(self, noise, labels):
        onehot = F.one_hot(labels, self.num_classes).float()
        h = self.fc1(torch.cat((noise, onehot), dim=1))
        h = self.fc2(torch.cat((h, noise), dim=1))
        h = self.fc3(torch.cat((h, noise), dim=1))
        return self.out(h).view(noise.size(0), *self.img_shape)


def within_class_std(features, labels, num_classes):
    """
    Root-mean-square deviation of each feature from its class mean in the batch.
    Close to 0 when every sample of a class is the same; larger when they vary.
    """
    onehot = F.one_hot(labels, num_classes).float()
    counts = onehot.sum(0).clamp(min=1).unsqueeze(1)
    class_means = onehot.t() @ features / counts
    residual = features - onehot @ class_means
    return torch.sqrt(residual.pow(2).mean() + 1e-8)


class Discriminator(nn.Module):
    def __init__(self, num_classes=10, img_shape=(1, 28, 28)):
        super().__init__()
        self.num_classes = num_classes
        self.fc1 = nn.Sequential(
            nn.Linear(num_classes + int(np.prod(img_shape)), 512), nn.LeakyReLU(0.2, inplace=True)
        )
        # +1 input: the within-class diversity statistic of the batch
        self.fc2 = nn.Sequential(nn.Linear(512 + 1, 256), nn.LeakyReLU(0.2, inplace=True))
        self.out = nn.Sequential(nn.Linear(256, 1), nn.Sigmoid())

    def forward(self, img, labels):
        onehot = F.one_hot(labels, self.num_classes).float()
        h = self.fc1(torch.cat((img.view(img.size(0), -1), onehot), dim=1))
        stat = within_class_std(h, labels, self.num_classes).expand(h.size(0), 1)
        return self.out(self.fc2(torch.cat((h, stat), dim=1)))
