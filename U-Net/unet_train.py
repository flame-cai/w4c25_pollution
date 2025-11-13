import os
import torch
import random
import numpy as np
from piq import ssim
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, RandomSampler


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.empty_cache()
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

key = 'pm1'

DATA_DIR = '../data'

FEATURES = {0: ['d2m', 'lsm', 'msl', 'pm1', 'pm10', 'pm2p5', 't2m', 'u10', 'v10', 'z']}
TARGETS = {0: [key]}

CHANNEL_RANGES = {
    'q': (9.999994e-09, 0.032425445),
    't': (212.23569, 326.78204),
    'u': (-60.930786, 59.631714),
    'v': (-62.36406, 63.22345),
    'z': (-4984.7656, 55513.16),
    'd2m': (207.47444, 305.9109),
    'lsm': (0.0, 1.0),
    'msl': (94235.875, 107080.56),
    'pm1': (0.0, 8.382739e-06),
    'pm10': (0.0, 3.922431e-05),
    'pm2p5': (0.0, 1.0603397e-05),
    't2m': (208.26045, 325.4682),
    'u10': (-38.362396, 35.20401),
    'v10': (-33.733612, 41.806244)
}

ACCUMULATION_STEPS = 2
EPOCHS = 200
BATCH_SIZE = 32 # 8, 16, 32
LEARNING_RATE = 0.001
LEADTIME_HOURS = 6 # 6, 12, 18, 24
INPUT_TIMESTEPS = 1 # 1 OR 2 (12 hrs apart)

SPLIT = 0.1
INPUT_SIZE = 256
OUTPUT_SIZE = 128
NUM_WORKERS = 12
STACKED = False # True, False
NORMALIZE = True # True, False
TARGET_SIZE = sum(len(v) for v in TARGETS.values())
TEST_PREFIXES = ('2024-')
FEATURE_SIZE = sum(len(v) for v in FEATURES.values()) * INPUT_TIMESTEPS

all_data = sorted(list({f[:13] for f in os.listdir(DATA_DIR) if f.endswith('.npz')}))
all_data = all_data[(INPUT_TIMESTEPS - 1) * 2 : -LEADTIME_HOURS // 6]
test_data = [f for f in all_data if f.startswith(TEST_PREFIXES)]
rest_data = [f for f in all_data if not f.startswith(TEST_PREFIXES)]
train_data, val_data = train_test_split(rest_data, test_size=SPLIT, random_state=SEED)
del all_data, rest_data
print(f"Train: {len(train_data)}, Validation: {len(val_data)}, Test: {len(test_data)}")

def normalize(data: np.ndarray, channel: str) -> np.ndarray:
    min_val, max_val = CHANNEL_RANGES[channel]
    max_abs = max(abs(min_val), abs(max_val))
    return data / max_abs

def denormalize(data: np.ndarray, channel: str) -> np.ndarray:
    min_val, max_val = CHANNEL_RANGES[channel]
    max_abs = max(abs(min_val), abs(max_val))
    return data * max_abs

class CAMSDataset(Dataset):
    def __init__(self, data):
        self.data = sorted(data)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        timestamp = datetime.strptime(self.data[idx], '%Y-%m-%d_%H')
        input_data = []
        for i in reversed(range(INPUT_TIMESTEPS)):
            t = []
            for p, f in FEATURES.items():
                pth = os.path.join(DATA_DIR, f"{(timestamp - timedelta(hours=12 * i)).strftime('%Y-%m-%d_%H')}_{p}.npz")
                if os.path.exists(pth):
                    data = np.load(pth)
                    for k in f:
                        d = data[k]
                        if NORMALIZE:
                            d = normalize(d, k)
                        t.append(d)
            input_data.append(t)            
        target_data = []
        for p, f in TARGETS.items():
            pth = os.path.join(DATA_DIR, f"{(timestamp + timedelta(hours=LEADTIME_HOURS)).strftime('%Y-%m-%d_%H')}_{p}.npz")
            if os.path.exists(pth):
                data = np.load(pth)
                for k in f:
                    d = data[k][64:192, 64:192]
                    if NORMALIZE:
                        d = normalize(d, k)
                    target_data.append(d)
        input_data = np.array(input_data)
        if STACKED:
            input_data = input_data.reshape(-1, INPUT_SIZE, INPUT_SIZE)
        target_data = np.array(target_data) - input_data[:, FEATURES[0].index(key), 64:192, 64:192]
        return input_data, np.array(target_data)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNet2D(nn.Module):
    def __init__(self, in_channels, out_channels, features=(16, 32, 64, 128, 256), bilinear=True):
        super().__init__()
        f1, f2, f3, f4, f5 = features
        self.inc = DoubleConv(in_channels, f1)
        self.down1 = Down(f1, f2)
        self.down2 = Down(f2, f3)
        self.down3 = Down(f3, f4)
        self.down4 = Down(f4, f5)
        self.down5 = Down(f5, f5)
        self.up1 = Up(f5 + f5, f4, bilinear)
        self.up2 = Up(f4 + f4, f3, bilinear)
        self.up3 = Up(f3 + f3, f2, bilinear)
        self.up4 = Up(f2 + f2, f1, bilinear)
        self.up5 = Up(f1 + f1, f1, bilinear)
        self.outc = nn.Conv2d(f1, out_channels, kernel_size=1)
        self.activation = nn.Tanh()
    def forward(self, x):
        if x.dim() == 5:
            B, T, C, H, W = x.size()
            x = x.view(B, T * C, H, W)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.down5(x5)
        u1 = self.up1(x6, x5)
        u2 = self.up2(u1, x4)
        u3 = self.up3(u2, x3)
        u4 = self.up4(u3, x2)
        u5 = self.up5(u4, x1)
        out = self.outc(u5)
        out = self.activation(out)
        out = out[..., 64:192, 64:192]
        return out

train_data = CAMSDataset(train_data)
val_data = CAMSDataset(val_data)

train_data = DataLoader(train_data, batch_size=BATCH_SIZE, sampler=RandomSampler(train_data), num_workers=NUM_WORKERS, pin_memory=True)
val_data = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

model = UNet2D(
    in_channels=FEATURE_SIZE,
    out_channels=TARGET_SIZE
).to(device)

def criterion(pred, target, input, alpha=0.7, delta=1.0):
    target = input[:, :, FEATURES[0].index(key), 64:192, 64:192] + target
    pred = input[:, :, FEATURES[0].index(key), 64:192, 64:192] + pred
    diff = pred - target
    abs_diff = torch.abs(diff)
    huber = torch.where(abs_diff < delta, 0.5 * diff**2, delta * (abs_diff - 0.5 * delta))
    huber_loss = torch.sqrt(huber.mean()) / torch.mean(target)
    pred_scaled = (pred + 1.0) / 2.0
    target_scaled = (target + 1.0) / 2.0
    ssim_val = ssim(pred_scaled, target_scaled, data_range=1.0)
    ssim_loss = 1 - ssim_val
    return alpha * huber_loss + (1 - alpha) * ssim_loss

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

best_val_loss = float('inf')
for epoch in tqdm(range(EPOCHS)):
    model.train()
    train_loss = 0.0
    optimizer.zero_grad()
    for batch_idx, (inputs, targets) in enumerate(train_data):
        inputs, targets = inputs.float().to(device), targets.float().to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets, inputs) / ACCUMULATION_STEPS
        loss.backward()
        if (batch_idx + 1) % ACCUMULATION_STEPS == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        train_loss += loss.item() * ACCUMULATION_STEPS
    train_loss /= len(train_data)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(val_data):
            inputs, targets = inputs.float().to(device), targets.float().to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets, inputs)
            val_loss += loss.item()
    val_loss /= len(val_data)
    scheduler.step()

    print(f'Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss}, Val Loss: {val_loss}')
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, f'unet_{key}_{LEADTIME_HOURS}.pt')

print('DONE')
