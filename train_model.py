import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR  # 【追加】スケジューラのインポート

# ==========================================
# 空洞畳み込み（Dilated Conv）を導入したモデル
# ==========================================
class KeystrokeImpactNet(nn.Module):
    def __init__(self, in_features=408, window_len=13):
        super(KeystrokeImpactNet, self).__init__()
        
        # 1層目: 局所的な特徴抽出 (Dilation=1, 受容野=3コマ)
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1, dilation=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        
        # 2層目: 少し広い文脈の抽出 (Dilation=2, 受容野=7コマ)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(256)
        
        # 3層目: 時間窓全体を捉える広い文脈抽出 (Dilation=3, 受容野=13コマ)
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=3, dilation=3)
        self.bn3 = nn.BatchNorm1d(256)
        
        # dilation に合わせて padding=dilation と設定することで、出力サイズ(window_len)を維持
        flattened_size = 256 * window_len
        
        self.fc1 = nn.Linear(flattened_size, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (Batch, Window, Features) -> (Batch, Features, Window)
        x = x.permute(0, 2, 1)
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ==========================================
# 学習処理 (pos_weight による打鍵重視学習 + LR Scheduler)
# ==========================================
def train(train_files: list):
    device = torch.device("cpu")
    print(f"使用デバイス: {device}")

    X_list = []
    y_list = []
    
    print(f"以下のファイルを読み込みます: {train_files}")
    for file in train_files:
        data = torch.load(file)
        X_list.append(data['X'])
        y_list.append(data['y'])
        
    X_tensor = torch.cat(X_list, dim=0)
    y_tensor = torch.cat(y_list, dim=0)
    
    dataset = TensorDataset(X_tensor, y_tensor.unsqueeze(1))
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    window_len = X_tensor.shape[1] 
    in_features = X_tensor.shape[2] 
    
    model = KeystrokeImpactNet(in_features=in_features, window_len=window_len).to(device)
    
    # --- 打鍵エリアと非打鍵エリアの比率から pos_weight を自動算出 ---
    total_pos = torch.sum(y_tensor).item()
    total_neg = torch.sum(1.0 - y_tensor).item()
    auto_pos_weight = torch.tensor([total_neg / max(total_pos, 1e-5)], dtype=torch.float32).to(device)
    
    print(f"正解ラベル総量 -> 打鍵エリア: {total_pos:.1f} | 非打鍵エリア: {total_neg:.1f}")
    print(f"自動設定された pos_weight: {auto_pos_weight.item():.2f}")
    
    # BCEWithLogitsLoss + pos_weight を使用
    criterion = nn.BCEWithLogitsLoss(pos_weight=auto_pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    epochs = 50
    # 【追加】学習率を 1e-3 から 1e-5 までコサインカーブで減衰させる
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    model.train()
    
    print(f"学習を開始します... (入力次元: {in_features}, 時間窓: {window_len})")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        # 【追加】1エポック終了ごとに学習率を更新
        scheduler.step()
            
        if (epoch + 1) % 10 == 0:
            # 【追加】現在の学習率を取得してログに表示
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f} | LR: {current_lr:.6f}")
            
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("モデルの保存完了: keystroke_model.pth")