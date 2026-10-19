import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

class KeystrokeImpactNet(nn.Module):
    # ★ in_features が片手分(204次元)になる
    def __init__(self, in_features=204, window_len=14):
        super(KeystrokeImpactNet, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1, dilation=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=3, dilation=3)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.fc1 = nn.Linear(256 * window_len, 64)
        self.dropout = nn.Dropout(0.3)
        # ★ 片手ずつ判定するため1次元出力に戻す
        self.fc_out = nn.Linear(64, 1) 

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc_out(x)

def train(train_files: list):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")

    X_list, y_list = [], []
    for file in train_files:
        data = torch.load(file, weights_only=False)
        if len(data['X_L']) > 0:
            X_list.append(data['X_L'])
            y_list.append(data['y_L'])
        if len(data['X_R']) > 0:
            X_list.append(data['X_R'])
            y_list.append(data['y_R'])
       
    # 左手データと右手データを縦に連結 (学習データ数が2倍になる)
    X_tensor = torch.cat(X_list, dim=0)
    y_tensor = torch.cat(y_list, dim=0)
   
    dataset = TensorDataset(X_tensor, y_tensor.unsqueeze(1))
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
   
    model = KeystrokeImpactNet(in_features=X_tensor.shape[2], window_len=X_tensor.shape[1]).to(device)
   
    total_pos = torch.sum(y_tensor).item()
    total_neg = torch.sum(1.0 - y_tensor).item()
    auto_pos_weight = torch.tensor([total_neg / max(total_pos, 1e-5)], dtype=torch.float32).to(device)
   
    criterion = nn.BCEWithLogitsLoss(pos_weight=auto_pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
   
    model.train()
    for epoch in range(50):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:02d}/50 | Loss: {epoch_loss/len(dataloader):.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
           
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("保存完了: keystroke_model.pth")