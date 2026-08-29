import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 1. Focal Loss の定義
# ==========================================
# ソフトラベル対応版 Focal Loss（train_model.py に適用）
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        probs = torch.sigmoid(inputs)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # 正解ラベル(targets) と 予測確率(probs) の距離に応じた重み付け
        error_factor = torch.abs(targets - probs)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        focal_loss = alpha_t * (error_factor ** self.gamma) * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ==========================================
# 2. 1D-ResNet 用の残差ブロック (ResBlock)
# ==========================================
class ResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # チャネル数や次元が変わる場合のスキップ接続（バイパス）調整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # 入力をそのまま足し合わせる（残差接続）
        out = self.relu(out)
        return out


# ==========================================
# 3. 新しいモデル構造 (1D-ResNet)
# ==========================================
class KeystrokeImpactNet(nn.Module):
    def __init__(self, in_features=378, window_len=13, hidden_dim=128):
        super(KeystrokeImpactNet, self).__init__()
        
        # 入力層
        self.in_conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        # 残差ブロックを3層重ねる（時間的な文脈を深く学習）
        self.layer1 = ResBlock1D(hidden_dim, hidden_dim)
        self.layer2 = ResBlock1D(hidden_dim, hidden_dim * 2)
        self.layer3 = ResBlock1D(hidden_dim * 2, hidden_dim * 2)
        
        # 時間窓サイズに依存しないプーリング層
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 最終判定用の全結合層
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (Batch, Time_Window, Features) -> (Batch, Features, Time_Window) へ変換
        x = x.permute(0, 2, 1)
        
        out = self.in_conv(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        
        out = self.global_pool(out).squeeze(-1) # 時間軸を潰す
        out = self.fc(out)
        return out


# ==========================================
# 4. 学習処理
# ==========================================
def train(train_files: list):
    # 【変更】強制的にCPUを使用するように完全固定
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
    
    # モデルをCPU上に配置
    model = KeystrokeImpactNet(in_features=in_features, window_len=window_len).to(device)
    
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    epochs = 50
    model.train()
    
    print(f"学習を開始します... (入力次元: {in_features}, 時間窓: {window_len})")
    print("モデル: 1D-ResNet | 損失関数: Focal Loss | 実行環境: CPU")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            # データをCPUへ転送
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f}")
            
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("モデルの保存完了: keystroke_model.pth")