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
    def __init__(self, in_features=378, window_len=9): # 【変更】in_features=378
        super(KeystrokeImpactNet, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(256)
        
        flattened_size = 256 * (window_len // 2)
        
        self.fc1 = nn.Linear(flattened_size, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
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
        return x

# -----------------------------------------
# 2. 学習ループ
# -----------------------------------------
def train(train_files: list):
    # データのロード（複数ファイルに対応）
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
    
    # テンソルから時間窓の長さ(window_len)と特徴量次元数(in_features: 378)を自動取得
    window_len = X_tensor.shape[1] 
    in_features = X_tensor.shape[2] 
    
    # 【変更】取得した in_features (378) を動的に設定
    model = KeystrokeImpactNet(in_features=in_features, window_len=window_len)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]))
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    epochs = 50
    model.train()
    
    print(f"学習を開始します... (入力次元: {in_features}, 時間窓: {window_len})")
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