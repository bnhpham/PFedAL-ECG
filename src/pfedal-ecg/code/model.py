"""The neural network, and one training / prediction step used by server and clients."""
import torch
import torch.nn as nn

from losses import improved_softmax_loss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def conv_block(c_in, c_out):
    # the kernel (1, 3) slides along the time axis only, so the 3 input rows are not mixed yet
    return [nn.Conv2d(c_in, c_out, kernel_size=(1, 3), padding=(0, 1)), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d((1, 2))]


class ECGNet(nn.Module):
    """Input: (batch, 1, 3, 128), output: one score per class (paper Fig. 3)."""

    def __init__(self, n_classes=4, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(*conv_block(1, 32), *conv_block(32, 64), *conv_block(64, 128), nn.Flatten())
        self.classifier = nn.Sequential(nn.Linear(128 * 3 * 16, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def split_layers(model):
    """Split the weights into base layers (convolutions, shared) and personal layers (BatchNorm and FC, stay on the client)."""
    conv = tuple(f"{name}." for name, module in model.named_modules() if isinstance(module, nn.Conv2d))
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base = {k: v for k, v in state.items() if k.startswith(conv)}
    return base, {k: v for k, v in state.items() if k not in base}


def make_optimizer(model, cfg, epochs_done=0):
    lr = cfg.lr * cfg.lr_decay ** epochs_done
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)


def train_epoch(model, X, y, optimizer, cfg, class_scale=None):
    """Show every beat to the model once, in random order. Then lower the learning rate a little."""
    model.train()
    
    for idx in torch.randperm(len(X)).split(cfg.batch_size):
        loss = improved_softmax_loss(model(X[idx].to(DEVICE)), y[idx].to(DEVICE), class_scale)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    for group in optimizer.param_groups:
        group["lr"] *= cfg.lr_decay


@torch.no_grad()
def predict_proba(model, X):
    """Probability of every class for every beat."""
    model.eval()
    return torch.cat([model(batch.to(DEVICE)).softmax(1).cpu() for batch in X.split(4096)]).numpy()
