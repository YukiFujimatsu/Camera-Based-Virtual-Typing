# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# -----------------------------------------
# 1. モデル定義 (1D-CNN for Time-Series)
# -----------------------------------------
class KeystrokeImpactNet(nn.Module):
    # 【変更点】in_featuresのデフォルトを126に変更
    def __init__(self, in_features=126, window_len=7):
        super(KeystrokeImpactNet, self).__init__()
        # Conv1dは (Batch, Channels, Length) を受け取るため、in_channels=126
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(256)
        
        # pooling後の系列長計算 (7 -> pool(2) -> 3)
        flattened_size = 256 * (window_len // 2)
        
        self.fc1 = nn.Linear(flattened_size, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, Features) -> (Batch, Features, Seq_Len) に変換
        x = x.permute(0, 2, 1)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x # BCEWithLogitsLossを使うためSigmoidはかけない

# -----------------------------------------
# 2. 学習ループ
# -----------------------------------------
def train():
    # データのロード
    data1 = torch.load('dataset_001_processed.pt')
    data2 = torch.load('dataset_002_processed.pt')
    
    X_tensor = torch.cat([data1['X'], data2['X']], dim=0)
    y_tensor = torch.cat([data1['y'], data2['y']], dim=0)
    
    # データセットとデータローダーの作成
    dataset = TensorDataset(X_tensor, y_tensor.unsqueeze(1))
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # タイムウィンドウの長さを取得
    window_len = X_tensor.shape[1] 
    
    # 【変更点】in_featuresを126に変更
    model = KeystrokeImpactNet(in_features=126, window_len=window_len)
    
    # 正例(打鍵)は圧倒的に少ないため、pos_weightで重み付け (仮で5.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    epochs = 50
    model.train()
    
    print("学習を開始します...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f}")
            
    torch.save(model.state_dict(), 'keystroke_model.pth')
    print("モデルの保存完了: keystroke_model.pth")

if __name__ == "__main__":
    train()