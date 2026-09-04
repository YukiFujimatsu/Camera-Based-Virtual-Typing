import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

# ==========================================
# CNN + Bidirectional GRU (CRNN) を導入したモデル
# ==========================================
class KeystrokeImpactNet(nn.Module):
    def __init__(self, in_features=408, window_len=13, hidden_dim=64):
        super(KeystrokeImpactNet, self).__init__()
        
        # 1. 局所特徴抽出（1D-CNN）
        # 座標・速度・加速度からコマごとの「指の状態」を抽出
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        
        # 2. 時系列軌跡解析（Bidirectional GRU）
        # 過去〜未来の流れ（指の振り下ろし・跳ね返り）を追跡
        self.gru = nn.GRU(
            input_size=128, 
            hidden_size=hidden_dim, 
            num_layers=1, 
            batch_first=True,
            bidirectional=True  # 未来3コマの文脈も活かすため双方向にする
        )
        
        # 3. 分類ヘッダー
        # 双方向のため hidden_dim * 2 次元
        self.fc1 = nn.Linear(hidden_dim * 2, 32)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        # x: (Batch, Window_Len, Features)
        
        # --- CNNパート ---
        # Conv1d は (Batch, Channels, Length) を期待するため転置
        x_cnn = x.permute(0, 2, 1) 
        x_cnn = self.relu(self.bn1(self.conv1(x_cnn)))
        x_cnn = self.relu(self.bn2(self.conv2(x_cnn)))
        
        # --- GRUパート ---
        # GRU は (Batch, Length, Channels) を期待するため戻す
        x_seq = x_cnn.permute(0, 2, 1) 
        gru_out, _ = self.gru(x_seq) # gru_out: (Batch, Window_Len, hidden_dim * 2)
        
        # 時間軸全体（Window_Lenコマ）のコンテキストを平均プーリングで集約
        feat = torch.mean(gru_out, dim=1) 
        
        # --- 全結合パート ---
        out = self.relu(self.fc1(feat))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out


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
    # 学習率を 1e-3 から 1e-5 までコサインカーブで減衰させる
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
            
        # 1エポック終了ごとに学習率を更新
        scheduler.step()
            
        if (epoch + 1) % 10 == 0:
            # 現在の学習率を取得してログに表示
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f} | LR: {current_lr:.6f}")
            
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("モデルの保存完了: keystroke_model.pth")