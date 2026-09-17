import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

# ==========================================
# 空洞畳み込み（Dilated Conv）を導入したモデル (マルチタスク版)
# ==========================================
class KeystrokeImpactNet(nn.Module):
    def __init__(self, in_features=408, window_len=13):
        super(KeystrokeImpactNet, self).__init__()
       
        # 1層目: 局所的な特徴抽出
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1, dilation=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
       
        # 2層目: 少し広い文脈の抽出
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(256)
       
        # 3層目: 時間窓全体を捉える広い文脈抽出
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=3, dilation=3)
        self.bn3 = nn.BatchNorm1d(256)
       
        flattened_size = 256 * window_len
        
        # 共通の全結合層
        self.fc1 = nn.Linear(flattened_size, 128)
        self.dropout = nn.Dropout(0.3)
        
        # ★【変更点】出力層を 3 に変更（0: 全体打鍵, 1: 左手打鍵, 2: 右手打鍵）
        self.fc_out = nn.Linear(128, 3)

    def forward(self, x):
        # x: (Batch, Window, Features) -> (Batch, Features, Window)
        x = x.permute(0, 2, 1)
       
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
       
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc_out(x)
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
        # yの形状は (Batch, 3) になっているはずです
        y_list.append(data['y'])
       
    X_tensor = torch.cat(X_list, dim=0)
    y_tensor = torch.cat(y_list, dim=0)
   
    # もし過去の1次元y_tensorが混ざっていた場合のエラー防止
    if len(y_tensor.shape) == 1 or y_tensor.shape[1] != 3:
        raise ValueError(f"エラー: 正解ラベル(y)の次元が不正です。再構築してください。(現在: {y_tensor.shape})")

    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
   
    window_len = X_tensor.shape[1]
    in_features = X_tensor.shape[2]

    model = KeystrokeImpactNet(in_features=in_features, window_len=window_len).to(device)
   
    # --- 3次元それぞれに対する pos_weight を自動算出 ---
    # [0: 全体, 1: 左手, 2: 右手] それぞれの正例・負例の割合を計算
    total_pos = torch.sum(y_tensor, dim=0) 
    total_neg = y_tensor.shape[0] - total_pos
    
    # ゼロ除算防止クリッピング
    total_pos_clipped = torch.clamp(total_pos, min=1.0)
    auto_pos_weight = (total_neg / total_pos_clipped).to(device)
   
    print(f"正解ラベル総量 -> 全体打鍵: {total_pos[0]:.1f} | 左手: {total_pos[1]:.1f} | 右手: {total_pos[2]:.1f}")
    print(f"自動設定された pos_weight -> 全体: {auto_pos_weight[0]:.2f} | 左手: {auto_pos_weight[1]:.2f} | 右手: {auto_pos_weight[2]:.2f}")
   
    # ★ 損失関数（各次元ごとに独立したBinary Cross Entropy）
    criterion = nn.BCEWithLogitsLoss(pos_weight=auto_pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
   
    epochs = 50
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
   
    model.train()
   
    print(f"学習を開始します... (入力次元: {in_features}, 時間窓: {window_len})")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X) # 出力: (Batch, 3)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
           
        scheduler.step()
           
        if (epoch + 1) % 10 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f} | LR: {current_lr:.6f}")
           
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("モデルの保存完了: keystroke_model.pth")