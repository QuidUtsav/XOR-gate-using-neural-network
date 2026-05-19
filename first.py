import torch
import torch.nn as nn

X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 =nn.Linear(2,4)
        self.layer2 = nn.Linear(4,1)
    
    def forward(self,x):
        x= torch.relu(self.layer1(x))
        x= self.layer2(x)
        return x
    
model = MLP()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(1000):
    optimizer.zero_grad()
    out = model(X)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()
    # if epoch%10==0:
    #     print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

with torch.no_grad():
    out = model(X)
    probs = torch.sigmoid(out)
    predictions = (probs > 0.5).float()
    print(predictions)
# 1. Define MLP class
# 2. Instantiate model, criterion, optimizer
# 3. Training loop — 100 epochs, print loss every 10
# 4. Print final predictions