import torch
import torch.nn as nn
import torch.nn.functional as F

class ImprovedASLModel(nn.Module):
    """
    Arquitectura híbrida CNN 1D + Bi-LSTM + Atención para reconocimiento de ASL.
    Entrada esperada:
      - (batch_size, seq_len, 2, 21, 3) o (batch_size, seq_len, 126)
    Salida:
      - Logits de dimensión (batch_size, num_classes)
    """
    def __init__(self, num_classes=77, dropout=0.3):
        super().__init__()
        
        # Bloque Convolucional 1D para extracción de características espaciales de los landmarks
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=126, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Bloque Recurrente Bidireccional (Bi-LSTM) para modelar dependencias temporales
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        
        # Mecanismo de Atención temporal
        self.attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # Clasificador Perceptrón Multicapa (MLP)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        # Aplanar landmarks si vienen con dimensiones de mano y coordenadas:
        # (batch, seq_len, 2, 21, 3) -> (batch, seq_len, 126)
        if x.dim() == 5:
            b, s = x.shape[0], x.shape[1]
            x = x.view(b, s, -1)
            
        # Conv1d espera forma (batch, canales, seq_len)
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        
        # LSTM espera forma (batch, seq_len, características)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)  # shape: (batch, seq_len, 512)
        
        # Cálculo de pesos de atención sobre la dimensión temporal
        attn_scores = self.attention(lstm_out)  # shape: (batch, seq_len, 1)
        attn_weights = F.softmax(attn_scores, dim=1)
        
        # Vector de contexto ponderado por atención
        context = torch.sum(attn_weights * lstm_out, dim=1)  # shape: (batch, 512)
        
        # Clasificación final
        logits = self.classifier(context)  # shape: (batch, num_classes)
        return logits


class CompactLSPModel(nn.Module):
    """
    Arquitectura compacta CNN 1D + Bi-GRU + Atención para Lengua de Señas Peruana (LSP).
    Cuando use_velocity=True, concatena la velocidad temporal (Δx) duplicando
    los canales de entrada (138 -> 276) y aplica LayerNorm + Dropout reforzado.
    """
    def __init__(self, num_classes, input_dim=138, hidden_dim=96, dropout=0.45, use_velocity=True):
        super().__init__()
        self.use_velocity = use_velocity
        eff_dim = input_dim * 2 if use_velocity else input_dim
        self.in_norm = nn.LayerNorm(eff_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(eff_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        if x.dim() == 5:
            b, s = x.shape[0], x.shape[1]
            x = x.view(b, s, -1)

        if self.use_velocity:
            vel = torch.zeros_like(x)
            vel[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
            x = torch.cat([x, vel], dim=-1)

        x = self.in_norm(x)
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)

        gru_out, _ = self.gru(x)
        attn_weights = F.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(attn_weights * gru_out, dim=1)
        return self.classifier(context)
