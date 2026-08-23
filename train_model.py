import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

class KeystrokeImpactNet(nn.Module):
    def __init__(self, in_features=378, window_len=13):
        super(KeystrokeImpactNet, self).__init__()
        # 時間方向の分解能を保つため MaxPool1d を除去
        self.conv1 = nn.Conv1d(in_channels=in_features, out_channels=128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(256)
        
        # プーリングなしのため window_len をそのまま使用
        flattened_size = 256 * window_len
        
        self.fc1 = nn.Linear(flattened_size, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train(train_files: list):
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
    
    model = KeystrokeImpactNet(in_features=in_features, window_len=window_len)
    
    # 0（非打鍵）と 1（打鍵）の比率から pos_weight を自動算出
    num_pos = torch.sum(y_tensor == 1).item()
    num_neg = torch.sum(y_tensor == 0).item()
    auto_pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32)
    
    print(f"正解ラベル比率 -> 打鍵(1): {num_pos} | 非打鍵(0): {num_neg}")
    print(f"自動設定された pos_weight: {auto_pos_weight.item():.2f}")
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=auto_pos_weight)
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