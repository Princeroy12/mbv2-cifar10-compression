"""CIFAR-10 data pipeline: normalization + augmentation."""
import torch
import torchvision
import torchvision.transforms as T

# Per-channel mean/std of the CIFAR-10 training set
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class Cutout:
    """Zero out one random square patch (DeVries & Taylor, 2017). Applied to a tensor."""

    def __init__(self, size=16):
        self.size = size

    def __call__(self, img):
        _, h, w = img.shape
        y = torch.randint(h, (1,)).item()
        x = torch.randint(w, (1,)).item()
        y1, y2 = max(0, y - self.size // 2), min(h, y + self.size // 2)
        x1, x2 = max(0, x - self.size // 2), min(w, x + self.size // 2)
        img[:, y1:y2, x1:x2] = 0.0
        return img


def get_transforms(cutout=True):
    train_tf = [
        T.RandomCrop(32, padding=4, padding_mode="reflect"),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
    if cutout:
        train_tf.append(Cutout(16))
    test_tf = [T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    return T.Compose(train_tf), T.Compose(test_tf)


def get_loaders(data_dir="./data", batch_size=128, workers=2, cutout=True, seed=42):
    train_tf, test_tf = get_transforms(cutout)
    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers,
        pin_memory=True, drop_last=True, generator=g, persistent_workers=workers > 0)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=256, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, test_loader


def get_calib_loader(data_dir="./data", batch_size=128, workers=2, seed=0):
    """Training images with the *test* transform (no augmentation) for activation calibration."""
    _, test_tf = get_transforms(cutout=False)
    ds = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=test_tf)
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True,
                                       num_workers=workers, generator=g)
