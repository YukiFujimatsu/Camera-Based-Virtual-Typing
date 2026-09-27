import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

class KeystrokeImpactNet(nn.Module):
    def __init__(self, in_features=408, window_len=13):
        super(KeystrokeImpactNet, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1, dilation=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=3, dilation=3)
        self.bn3 = nn.BatchNorm1d(256)
        
        self.fc1 = nn.Linear(256 * window_len, 128)
        self.dropout = nn.Dropout(0.3)
        # ★ 出力を 3次元 (全体, 左手, 右手) に戻す
        self.fc_out = nn.Linear(128, 3) 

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
        X_list.append(data['X'])
        y_list.append(data['y'])
       
    X_tensor = torch.cat(X_list, dim=0)
    y_tensor = torch.cat(y_list, dim=0)
   
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
   
    model = KeystrokeImpactNet(in_features=X_tensor.shape[2], window_len=X_tensor.shape[1]).to(device)
   
    # ★ 3つの次元それぞれに pos_weight を計算
    total_pos = torch.sum(y_tensor, dim=0)
    total_neg = y_tensor.shape[0] - total_pos
    total_pos_clipped = torch.clamp(total_pos, min=1.0)
    auto_pos_weight = (total_neg / total_pos_clipped).to(device)
   
    print(f"正解ラベル総量 -> 全体打鍵: {total_pos[0]:.1f} | 左手: {total_pos[1]:.1f} | 右手: {total_pos[2]:.1f}")
   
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