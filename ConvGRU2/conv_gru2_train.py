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

NUM_LAYERS = 3
HIDDEN_SIZE = [128, 64, 128]
KERNEL_SIZE = 3
DROPOUT = [0.3, 0.2, 0.3]
EPOCHS = 20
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

class ConvGRUCell(nn.Module):
    def __init__(self, input_size, hidden_size, kernel_size):
        super().__init__()
        self.hidden_size = hidden_size
        padding = kernel_size // 2
        self.conv_zr = nn.Conv2d(in_channels=input_size + hidden_size, out_channels=2 * hidden_size, kernel_size=kernel_size, padding=padding)
        self.conv_h = nn.Conv2d(in_channels=input_size + hidden_size, out_channels=hidden_size, kernel_size=kernel_size, padding=padding)
    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)
        zr = self.conv_zr(combined)
        z, r = torch.split(zr, self.hidden_size, dim=1)
        z = torch.sigmoid(z)
        r = torch.sigmoid(r)
        combined_r = torch.cat([x, r * h], dim=1)
        h_tilde = torch.tanh(self.conv_h(combined_r))
        h_new = (1 - z) * h + z * h_tilde
        return h_new

class ConvGRU(nn.Module):
    def __init__(self, input_size, output_size, num_layers, hidden_size, kernel_size, dropout):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.hidden_sizes = hidden_size if isinstance(hidden_size, list) else [int(hidden_size)] * num_layers
        self.kernel_sizes = kernel_size if isinstance(kernel_size, list) else [int(kernel_size)] * num_layers
        dropouts = dropout if isinstance(dropout, list) else [float(dropout)] * num_layers
        assert all(len(lst) == num_layers for lst in (self.hidden_sizes, self.kernel_sizes, dropouts)), "All config lists must match num_layers"
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for i in range(num_layers):
            in_channel = input_size if i == 0 else self.hidden_sizes[i - 1]
            self.layers.append(ConvGRUCell(in_channel, self.hidden_sizes[i], self.kernel_sizes[i]))
            self.dropouts.append(nn.Dropout(dropouts[i]) if i < num_layers - 1 and dropouts[i] > 0 else nn.Identity())
        self.output = nn.Conv2d(self.hidden_sizes[-1], output_size, kernel_size=1)
        self.activation = nn.Tanh()
    def forward(self, x, hidden=None):
        B, T, C, H, W = x.size()
        device, dtype = x.device, x.dtype
        if hidden is None:
            hidden = [torch.zeros(B, hs, H, W, device=device, dtype=dtype) for hs in self.hidden_sizes]
        for t in range(T):
            input_t = x[:, t]
            for i, (cell, dropout) in enumerate(zip(self.layers, self.dropouts)):
                h = hidden[i]
                h = cell(input_t, h)
                input_t = dropout(h)
                hidden[i] = h
        output = self.output(input_t)
        output = self.activation(output)
        output = output[..., 64:192, 64:192]
        return output, hidden

train_data = CAMSDataset(train_data)
val_data = CAMSDataset(val_data)

train_data = DataLoader(train_data, batch_size=BATCH_SIZE, sampler=RandomSampler(train_data), num_workers=NUM_WORKERS, pin_memory=True)
val_data = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

model = ConvGRU(
    input_size=FEATURE_SIZE,
    output_size=TARGET_SIZE,
    num_layers=NUM_LAYERS,
    hidden_size=HIDDEN_SIZE,
    kernel_size=KERNEL_SIZE,
    dropout=DROPOUT
).to(device)

def criterion(pred, target, input, alpha=0.75):
    target = input[:, :, FEATURES[0].index(key), 64:192, 64:192] + target
    pred = input[:, :, FEATURES[0].index(key), 64:192, 64:192] + pred
    pred_scaled = (pred + 1.0) / 2.0
    target_scaled = (target + 1.0) / 2.0
    rmse = torch.sqrt(F.mse_loss(pred, target)) / torch.mean(target)
    ssim_val = ssim(pred_scaled, target_scaled, data_range=1.0)
    ssim_loss = 1 - ssim_val
    return alpha * rmse + (1 - alpha) * ssim_loss

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

best_val_loss = float('inf')
for epoch in tqdm(range(EPOCHS)):
    model.train()
    train_loss = 0.0
    for batch_idx, (inputs, targets) in enumerate(tqdm(train_data, desc=f'Training {epoch+1}/{EPOCHS}', leave=False)):
        inputs = inputs.float().to(device)
        targets = targets.float().to(device)
        optimizer.zero_grad()
        outputs, _ = model(inputs)
        loss = criterion(outputs, targets, inputs)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_data)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(tqdm(val_data, desc=f'Validation {epoch+1}/{EPOCHS}', leave=False)):
            inputs = inputs.float().to(device)
            targets = targets.float().to(device)
            outputs, _ = model(inputs)
            loss = criterion(outputs, targets, inputs)
            val_loss += loss.item()
    val_loss /= len(val_data)

    scheduler.step(val_loss)

    print(f'Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss}, Val Loss: {val_loss}')
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, f'conv_gru2_{key}_{LEADTIME_HOURS}.pt')

print('DONE')
