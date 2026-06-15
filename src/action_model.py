import torch
import torch.nn as nn

# Suç Kategorileri (Sınıf İndeksleri)
ACTION_CLASSES = {
    0: "Normal",
    1: "Fighting",
    2: "Assault",
    3: "Shoplifting",
    4: "Robbery",
    5: "Stealing",
    6: "Burglary",
    7: "Vandalism"
}

# UI'daki Davranış LED gruplarına eşleştirme
ACTION_TO_GROUP = {
    "Fighting":    "kavga",
    "Assault":     "kavga",
    "Shoplifting": "hirsizlik",
    "Robbery":     "hirsizlik",
    "Stealing":    "hirsizlik",
    "Burglary":    "hirsizlik",
    "Vandalism":   "vandalizm"
}

class ActionClassifier(nn.Module):
    """
    ResNet-50 özellik vektörünü alıp (2048-dim) 
    hangi suçun işlendiğini (8 sınıf) tahmin eden çok sınıflı MLP.
    """
    def __init__(self, input_dim: int = 2048, num_classes: int = 8, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, num_classes)
            # CrossEntropyLoss kullanacağımız için Softmax'a gerek yok
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, input_dim) veya (input_dim,)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)

def load_action_model(path: str, device: str = "cpu") -> ActionClassifier:
    """Kaydedilmiş action classifier modelini yükle."""
    checkpoint = torch.load(path, map_location=device)
    model = ActionClassifier(input_dim=checkpoint.get("input_dim", 2048), num_classes=8)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model
