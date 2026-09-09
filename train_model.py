import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

NUM_KEYS = 52  # build_dataset.py の TARGET_KEYS の数に合わせる

class KeystrokeMultiTaskNet(nn.Module):
    def __init__(self, in_features=408, window_len=13, num_keys=52):
        super(KeystrokeMultiTaskNet, self).__init__()
        self.conv1 = nn.Conv1d(in_features, 128, kernel_size=3, padding=1, dilation=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=2, dilation=2)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=3, padding=3, dilation=3)
        self.bn3 = nn.BatchNorm1d(256)
       
        # 【新規】時系列の文脈（押し込みと跳ね返りの流れ）を学習する双方向GRU
        self.gru = nn.GRU(
            input_size=256, hidden_size=128, 
            num_layers=1, batch_first=True, bidirectional=True
        )
       
        # Bi-GRUの出力は 128 * 2 = 256次元
        self.fc_shared = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.3)
        
        self.fc_impact = nn.Linear(128, 1)
        self.fc_key = nn.Linear(128, num_keys)

    def forward(self, x):
        # 1. 局所的な特徴抽出 (CNN)
        x = x.permute(0, 2, 1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
       
        # 2. 時系列の文脈抽出 (GRU)
        x = x.permute(0, 2, 1) # (Batch, Window, Channels)に戻す
        gru_out, _ = self.gru(x)
        
        # 最後のタイムステップの出力を取得
        shared_feat = gru_out[:, -1, :]
        
        # 3. 分類器
        shared_feat = self.relu(self.fc_shared(shared_feat))
        shared_feat = self.dropout(shared_feat)
        
        out_impact = self.fc_impact(shared_feat)
        out_key = self.fc_key(shared_feat)
        return out_impact, out_key

def train(train_files: list):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_list, y_list, y_key_list = [], [], []
    for file in train_files:
        data = torch.load(file)
        X_list.append(data['X'])
        y_list.append(data['y'])
        y_key_list.append(data['y_key'])
       
    X_tensor = torch.cat(X_list, dim=0)
    y_tensor = torch.cat(y_list, dim=0)
    y_key_tensor = torch.cat(y_key_list, dim=0)
   
    dataset = TensorDataset(X_tensor, y_tensor.unsqueeze(1), y_key_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
   
    model = KeystrokeMultiTaskNet(in_features=X_tensor.shape[2], window_len=X_tensor.shape[1]).to(device)
   
    # --- 1. Impact予測用の pos_weight ---
    total_pos = torch.sum(y_tensor).item()
    total_neg = torch.sum(1.0 - y_tensor).item()
    
    # 【修正】pos_weight が大きすぎるとベースラインが浮くため、係数(0.1)を掛けて抑え込む
    raw_weight = total_neg / max(total_pos, 1e-5)
    adjusted_weight = max(1.0, raw_weight * 0.1) 
    auto_pos_weight = torch.tensor([adjusted_weight], dtype=torch.float32).to(device)
    
    criterion_impact = nn.BCEWithLogitsLoss(pos_weight=auto_pos_weight)

    # --- 2. Key予測用の pos_weight の計算 ---
    valid_key_mask = (y_tensor > 0.1).squeeze()
    valid_y_key = y_key_tensor[valid_key_mask]
    
    if len(valid_y_key) > 0:
        key_pos = torch.sum(valid_y_key, dim=0)
        key_neg = len(valid_y_key) - key_pos
        key_pos_weight = key_neg / torch.clamp(key_pos, min=1.0)
        
        # 【変更】20.0 は強すぎたため、10.0 に下げて過学習を防ぐ
        key_pos_weight = torch.clamp(key_pos_weight, max=10.0)
    else:
        key_pos_weight = torch.ones(NUM_KEYS)
        
    criterion_key = nn.BCEWithLogitsLoss(pos_weight=key_pos_weight.to(device), reduction='none')
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 50
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
   
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y, batch_y_key in dataloader:
            batch_X, batch_y, batch_y_key = batch_X.to(device), batch_y.to(device), batch_y_key.to(device)

            optimizer.zero_grad()
            out_impact, out_key = model(batch_X)
            
            loss_impact = criterion_impact(out_impact, batch_y)
            
            # --- Weighted Loss for Key Classification ---
            # 【変更】打鍵の「頂上付近（確信度の高いフレーム）」のみに絞る
            mask = (batch_y > 0.4).squeeze(-1) 
            
            if mask.sum() > 0:
                loss_k_unreduced = criterion_key(out_key[mask], batch_y_key[mask])
                weights = batch_y[mask] 
                weighted_loss_k = (loss_k_unreduced * weights).mean()
                
                # 【変更】厳選された純度の高いフレームのみで学習するため、比重を 1.0 に戻す
                loss = loss_impact + 1.0 * weighted_loss_k
            else:
                loss = loss_impact
                
            loss.backward()
            
            # 【重要】勾配クリッピングを追加し、突発的なLossの爆発を抑え込む
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            
            optimizer.step()
            epoch_loss += loss.item()
           
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f} | LR: {current_lr:.6f}")
           
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("モデルの保存完了: keystroke_model.pth")