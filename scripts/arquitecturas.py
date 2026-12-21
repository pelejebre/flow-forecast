#--------------------------INDICE--------------------------
"""
1.  `LSTMModel(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2)`
    *   Arquitectura LSTM básica multivariada / univariada para forecasting multi-step.
2.  `KGELoss(eps=1e-6)`
    *   Criterio de pérdida hidrológica diferenciable Kling-Gupta Efficiency (KGE) en PyTorch.
3.  `EncoderDecoderLSTM(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2)`
    *   Arquitectura Seq2Seq (Encoder-Decoder) autorregresiva para forecasting coherente de caudal.
4.  `EncoderDecoderAttentionLSTM(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2)`
    *   Arquitectura Seq2Seq (Encoder-Decoder) con mecanismo de atención temporal para caudal.
5.  `EncoderDecoderCoupledAttentionLSTM(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2)`
    *   Arquitectura Seq2Seq (Encoder-Decoder) con mecanismo de atención temporal acoplado y escalado.
6.  `EncoderDecoderCoupledResidualAttentionLSTM(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2)`
    *   Arquitectura Seq2Seq con atención Luong escalada, contexto acoplado y conexión residual.
7.  `PositionalEncoding(d_model, max_len=5000)`
    *   Codificación posicional sinusoidal clásica para inyectar información de orden temporal en las representaciones proyectadas del Transformer.
8.  `EncoderDecoderResidualAttentionLSTM(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2)`
    *   Arquitectura Secuencia a Secuencia (Seq2Seq) con Atención Residual No Saturante (Residual Linear Attention).
9.  `build_tcn_backbone(input_dim, num_channels=[48, 48, 48, 48, 48], kernel_size=3, dropout=0.2)`
    *   Construye el extractor convolucional temporal causal (TCN backbone) canónico.
10. `TemporalConvolutionalNetwork(input_dim, output_dim, num_channels=[48, 48, 48, 48, 48], kernel_size=3, dropout=0.2)`
    *   Arquitectura TCN (Temporal Convolutional Network) causal y dilatada pura con bloques residuales para Time Series Forecasting multivariado.
11. `TCNLSTMModel(input_dim=33, output_dim=24, num_channels=None, kernel_size=3, lstm_hidden=48, lstm_layers=1, dropout=0.2)`
    *   Arquitectura híbrida TCN-LSTM que aplica una TCN como pre-extractor secuencial y una LSTM como decodificador autorregresivo.
12. `TemporalTransformerEncoder(input_dim=33, output_dim=24, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2)`
    *   Arquitectura Transformer Encoder Temporal Directo (Exp019) con self-attention global sobre ventana histórica (70.808 parámetros).
13. `TemporalTransformerEncoderLearnedPooling(input_dim=33, output_dim=24, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2)`
    *   Arquitectura Transformer Encoder con pooling temporal aprendido mediante query única (Exp020) sobre ventana histórica (70.872 parámetros).
14. `AttentionGRUFCN(input_dim=39, output_dim=24, hidden_dim=64, ...)`
    *   Ramas paralelas GRU con atención aditiva y FCN causal sobre historia, con salida directa multihorizonte (C2-009).
15. `AdditiveTemporalAttention(input_dim, attention_dim=32)`
    *   Atención temporal aditiva reutilizable; devuelve contexto y pesos sobre la historia.
16. `ParallelAttentionLSTMTCN(input_dim=39, output_dim=24, hidden_dim=64, ...)`
    *   Híbrido C2-010 paralelo LSTM/TCN con dos atenciones independientes y salida directa [B,24,1].
        Configuración canónica: 86.650 parámetros, historia de 72 h y campo local TCN de 29 h.
17. `RelativeFloodSmoothL1(scale_a, min_b, q95_train, mean_train_pair_weight, ...)`
    *   Pérdida C2-010 relativa SmoothL1 con inversión cúbica sin recorte, peso de caudal alto 5,
        peso de horizonte doce 3 y normalizador fijo de Train. No reproduce DHuber original.
        Autorización de ubicación: training_authorization_c2_exp010_v2.json; v1 permanece intacta.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def build_tcn_backbone(input_dim, num_channels=None, kernel_size=3, dropout=0.2):
    """
    Construye el extractor convolucional temporal causal (TCN backbone) canónico.
    Garantiza estricta identidad arquitectural entre Exp017 (TCN pura) y Exp018 (TCN-LSTM).
    """
    if num_channels is None:
        num_channels = [48, 48, 48, 48, 48]
    layers = []
    for i in range(len(num_channels)):
        dilation_size = 2 ** i
        in_channels = input_dim if i == 0 else num_channels[i - 1]
        out_channels = num_channels[i]
        padding = (kernel_size - 1) * dilation_size
        layers.append(
            TemporalBlock(
                in_channels, out_channels, kernel_size,
                stride=1, dilation=dilation_size, padding=padding,
                dropout=dropout
            )
        )
    return nn.Sequential(*layers)

class LSTMModel(nn.Module):
    """
    Arquitectura LSTM clásica multicapa para forecasting de series temporales multi-step.
    Proyecta el último estado oculto hacia la secuencia del horizonte de salida.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :]).unsqueeze(2)  # Shape: (batch, output_dim, 1)


class KGELoss(nn.Module):
    """
    Función de pérdida diferenciable basada en la Eficiencia de Kling-Gupta (KGE).
    Maximiza la KGE minimizando (1 - KGE), forzando la conservación del volumen (sesgo),
    la variabilidad (desviación estándar) y la correlación lineal del hidrograma.
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, y_pred, y_true):
        # Aplanar tensores para calcular estadísticas globales del lote
        y_pred = y_pred.reshape(-1)
        y_true = y_true.reshape(-1)
        
        mean_pred = torch.mean(y_pred)
        mean_true = torch.mean(y_true)
        
        std_pred = torch.std(y_pred)
        std_true = torch.std(y_true)
        
        # 1. Coeficiente de correlación de Pearson (r)
        cov = torch.mean((y_pred - mean_pred) * (y_true - mean_true))
        r = cov / (std_pred * std_true + self.eps)
        
        # 2. Relación de variabilidad (alpha)
        alpha = std_pred / (std_true + self.eps)
        
        # 3. Sesgo medio (beta)
        beta = mean_pred / (mean_true + self.eps)
        
        # Cálculo de KGE
        kge = 1.0 - torch.sqrt((r - 1.0)**2 + (alpha - 1.0)**2 + (beta - 1.0)**2 + self.eps)
        
        # Retornamos 1 - KGE como pérdida a minimizar
        return 1.0 - kge


class EncoderDecoderLSTM(nn.Module):
    """
    Arquitectura Secuencia a Secuencia (Seq2Seq) con retroalimentación autorregresiva.
    El Encoder procesa la secuencia física del lookback; el Decoder genera el horizonte
    futuro paso a paso alimentando secuencialmente su propia predicción anterior.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # Encoder: Procesa la secuencia multivariada de entrada
        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Decoder: Genera de forma autorregresiva el caudal futuro
        self.decoder = nn.LSTM(
            1, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, teacher_forcing_ratio=0.0, y_true=None):
        batch_size = x.size(0)
        
        # 1. Fase de Codificación (Encoder)
        _, (hn, cn) = self.encoder(x)
        
        # 2. Inicializar la entrada del Decoder con el último caudal real conocido (índice 0)
        dec_input = x[:, -1, 0].unsqueeze(1).unsqueeze(2)  # Shape: (batch_size, 1, 1)
        
        outputs = []
        for t in range(self.output_dim):
            out, (hn, cn) = self.decoder(dec_input, (hn, cn))
            pred = self.fc(out)  # Shape: (batch_size, 1, 1)
            outputs.append(pred)
            
            if teacher_forcing_ratio > 0.0 and y_true is not None:
                dec_input = y_true[:, t, :].unsqueeze(1)
            else:
                dec_input = pred.detach()
                
        outputs = torch.cat(outputs, dim=1)  # Shape: (batch_size, output_dim, 1)
        return outputs


class EncoderDecoderAttentionLSTM(nn.Module):
    """
    Arquitectura Secuencia a Secuencia (Seq2Seq) con mecanismo de atención temporal (Luong General).
    El Encoder procesa la secuencia física del lookback; el Decoder genera el horizonte
    futuro paso a paso, utilizando atención sobre todos los estados ocultos del Encoder.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # Encoder: Procesa la secuencia multivariada de entrada
        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Decoder: Genera de forma autorregresiva el caudal futuro
        self.decoder = nn.LSTM(
            1, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Mecanismo de Atención
        self.attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.concat_linear = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, teacher_forcing_ratio=0.0, y_true=None):
        batch_size = x.size(0)
        
        # 1. Fase de Codificación (Encoder)
        encoder_outputs, (hn, cn) = self.encoder(x)
        
        # 2. Inicializar la entrada del Decoder con el último caudal real conocido (índice 0)
        dec_input = x[:, -1, 0].unsqueeze(1).unsqueeze(2)  # Shape: (batch_size, 1, 1)
        
        outputs = []
        for t in range(self.output_dim):
            # Paso del Decoder
            out, (hn, cn) = self.decoder(dec_input, (hn, cn))  # out: (batch_size, 1, hidden_dim)
            
            # Cálculo de Atención (Luong General)
            # score = out * W * encoder_outputs
            attn_projected = self.attn(encoder_outputs)  # (batch_size, input_length, hidden_dim)
            scores = torch.bmm(out, attn_projected.transpose(1, 2))  # (batch_size, 1, input_length)
            attn_weights = torch.softmax(scores, dim=-1)  # (batch_size, 1, input_length)
            
            # Vector de contexto
            context = torch.bmm(attn_weights, encoder_outputs)  # (batch_size, 1, hidden_dim)
            
            # Combinación de out y context
            concat_input = torch.cat([out, context], dim=-1)  # (batch_size, 1, 2 * hidden_dim)
            concat_output = torch.tanh(self.concat_linear(concat_input))  # (batch_size, 1, hidden_dim)
            
            pred = self.fc(concat_output)  # Shape: (batch_size, 1, 1)
            outputs.append(pred)
            
            if teacher_forcing_ratio > 0.0 and y_true is not None:
                dec_input = y_true[:, t, :].unsqueeze(1)
            else:
                dec_input = pred.detach()
                
        outputs = torch.cat(outputs, dim=1)  # Shape: (batch_size, output_dim, 1)
        return outputs


class EncoderDecoderCoupledAttentionLSTM(nn.Module):
    """
    Arquitectura Secuencia a Secuencia (Seq2Seq) con mecanismo de atención temporal
    acoplado (Luong General) y escalado para evitar la saturación de softmax.
    En cada paso del decoder, se concatena el vector de contexto del paso anterior
    con el caudal predicho/real, acoplando la recurrencia con la atención.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # Encoder: Procesa la secuencia multivariada de entrada
        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Decoder: Procesa la entrada (caudal t_prev, 1) + vector de contexto (hidden_dim)
        # Dimensión de entrada = 1 + hidden_dim
        self.decoder = nn.LSTM(
            1 + hidden_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Mecanismo de Atención
        self.attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.concat_linear = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, teacher_forcing_ratio=0.0, y_true=None):
        batch_size = x.size(0)
        
        # 1. Fase de Codificación (Encoder)
        encoder_outputs, (hn, cn) = self.encoder(x)
        
        # 2. Inicializar la entrada del Decoder con el último caudal real conocido
        dec_input_caudal = x[:, -1, 0].unsqueeze(1).unsqueeze(2)  # Shape: (batch_size, 1, 1)
        
        # Inicializar el vector de contexto a ceros
        context = torch.zeros(batch_size, 1, self.hidden_dim, device=x.device)
        
        outputs = []
        for t in range(self.output_dim):
            # Concatenar la entrada de caudal con el vector de contexto del paso anterior
            dec_input = torch.cat([dec_input_caudal, context], dim=-1)  # Shape: (batch_size, 1, 1 + hidden_dim)
            
            # Paso del Decoder
            out, (hn, cn) = self.decoder(dec_input, (hn, cn))  # out: (batch_size, 1, hidden_dim)
            
            # Cálculo de Atención (Luong General Escalado)
            # score = (out * W * encoder_outputs) / sqrt(hidden_dim)
            attn_projected = self.attn(encoder_outputs)  # (batch_size, input_length, hidden_dim)
            scores = torch.bmm(out, attn_projected.transpose(1, 2))  # (batch_size, 1, input_length)
            scores = scores / (self.hidden_dim ** 0.5)  # Escalado para evitar saturación del softmax
            
            attn_weights = torch.softmax(scores, dim=-1)  # (batch_size, 1, input_length)
            
            # Vector de contexto
            context = torch.bmm(attn_weights, encoder_outputs)  # (batch_size, 1, hidden_dim)
            
            # Combinación de out y context
            concat_input = torch.cat([out, context], dim=-1)  # (batch_size, 1, 2 * hidden_dim)
            concat_output = torch.tanh(self.concat_linear(concat_input))  # (batch_size, 1, hidden_dim)
            
            pred = self.fc(concat_output)  # Shape: (batch_size, 1, 1)
            outputs.append(pred)
            
            if teacher_forcing_ratio > 0.0 and y_true is not None:
                dec_input_caudal = y_true[:, t, :].unsqueeze(1)
            else:
                dec_input_caudal = pred.detach()
                
        outputs = torch.cat(outputs, dim=1)  # Shape: (batch_size, output_dim, 1)
        return outputs


class EncoderDecoderCoupledResidualAttentionLSTM(nn.Module):
    """
    Arquitectura Seq2Seq con atención Luong escalada, contexto acoplado y
    fusión residual lineal no saturante.

    El decoder recibe en cada paso el caudal previo y el contexto atencional
    calculado en el paso anterior. Tras recalcular la atención, la predicción
    usa ``out + context_linear(context)`` sin una activación ``tanh`` para no
    comprimir las amplitudes de las crecidas.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Caudal previo (1) + contexto atendido del paso anterior.
        self.decoder = nn.LSTM(
            1 + hidden_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_linear = nn.Linear(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, teacher_forcing_ratio=0.0, y_true=None):
        batch_size = x.size(0)
        encoder_outputs, (hn, cn) = self.encoder(x)

        dec_input_caudal = x[:, -1, 0].unsqueeze(1).unsqueeze(2)
        context = torch.zeros(
            batch_size, 1, self.hidden_dim, device=x.device, dtype=x.dtype
        )

        outputs = []
        for t in range(self.output_dim):
            dec_input = torch.cat([dec_input_caudal, context], dim=-1)
            out, (hn, cn) = self.decoder(dec_input, (hn, cn))

            attn_projected = self.attn(encoder_outputs)
            scores = torch.bmm(out, attn_projected.transpose(1, 2))
            scores = scores / (self.hidden_dim ** 0.5)
            attn_weights = torch.softmax(scores, dim=-1)
            context = torch.bmm(attn_weights, encoder_outputs)

            # Fusión residual lineal no saturante: sin tanh.
            combined = out + self.context_linear(context)
            pred = self.fc(combined)
            outputs.append(pred)

            if teacher_forcing_ratio > 0.0 and y_true is not None:
                dec_input_caudal = y_true[:, t, :].unsqueeze(1)
            else:
                dec_input_caudal = pred.detach()

        return torch.cat(outputs, dim=1)


class PositionalEncoding(nn.Module):
    """
    Codificación posicional sinusoidal clásica para inyectar información de orden
    temporal en las representaciones proyectadas del Transformer.
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        import math
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return x


class EncoderDecoderResidualAttentionLSTM(nn.Module):
    """
    Arquitectura Secuencia a Secuencia (Seq2Seq) con Atención Residual No Saturante (Residual Linear Attention).
    Elimina el cuello de botella compresivo tanh(concat) de la atención Luong clásica,
    sustituyéndolo por una proyección de contexto escalada y una conexión residual aditiva
    sin límites de saturación: pred = FC(out + W_c * context).
    Esto preserva la dinámica de extremos hidrológicos (crecidas extraordinarias)
    a la vez que retiene la consulta temporal a los 72 pasos antecedentes para evitar
    la deriva en horizontes lejanos (t+24h).
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        # Encoder: Procesa la secuencia multivariada de entrada
        self.encoder = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Decoder: Genera de forma autorregresiva el caudal futuro
        self.decoder = nn.LSTM(
            1, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Mecanismo de Atención Luong con Escalamiento
        self.attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # Proyección lineal de contexto (sin saturación tanh)
        self.context_linear = nn.Linear(hidden_dim, hidden_dim)
        # Capa de salida final hacia caudal físico escalado
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, teacher_forcing_ratio=0.0, y_true=None):
        batch_size = x.size(0)

        # 1. Fase de Codificación (Encoder)
        encoder_outputs, (hn, cn) = self.encoder(x)

        # 2. Inicializar la entrada del Decoder con el último caudal real conocido (índice 0)
        dec_input = x[:, -1, 0].unsqueeze(1).unsqueeze(2)  # Shape: (batch_size, 1, 1)

        outputs = []
        for t in range(self.output_dim):
            # Paso del Decoder
            out, (hn, cn) = self.decoder(dec_input, (hn, cn))  # out: (batch_size, 1, hidden_dim)

            # Cálculo de Atención Luong General Escalada
            attn_projected = self.attn(encoder_outputs)  # (batch_size, input_length, hidden_dim)
            scores = torch.bmm(out, attn_projected.transpose(1, 2)) / (self.hidden_dim ** 0.5)
            attn_weights = torch.softmax(scores, dim=-1)  # (batch_size, 1, input_length)

            # Vector de contexto atendido
            context = torch.bmm(attn_weights, encoder_outputs)  # (batch_size, 1, hidden_dim)

            # Combinación residual aditiva no saturante
            context_proj = self.context_linear(context)
            combined = out + context_proj  # Bypass residual aditivo sin saturación tanh

            pred = self.fc(combined)  # Shape: (batch_size, 1, 1)
            outputs.append(pred)

            if teacher_forcing_ratio > 0.0 and y_true is not None:
                dec_input = y_true[:, t, :].unsqueeze(1)
            else:
                dec_input = pred.detach()

        outputs = torch.cat(outputs, dim=1)  # Shape: (batch_size, output_dim, 1)
        return outputs


class Chomp1d(nn.Module):
    """
    Recorta el padding sobrante del extremo derecho para garantizar causalidad estricta.
    """
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class ChannelLayerNorm(nn.Module):
    """
    Normalización LayerNorm aplicada exclusivamente a lo largo de la dimensión de canales
    en cada paso temporal de forma aislada, garantizando 0 fuga temporal (causalidad pura).
    """
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # [B, C, T] -> [B, T, C]
        x = x.transpose(1, 2)
        x = self.norm(x)
        # [B, T, C] -> [B, C, T]
        return x.transpose(1, 2)


class TemporalBlock(nn.Module):
    """
    Bloque residual TCN con dos convoluciones 1D causales dilatadas,
    ChannelLayerNorm (normalización por canales estrictamente local a cada paso temporal,
    sin fuga temporal), activación ReLU, Dropout y conexión residual
    (con proyección 1x1 si cambia la dimensión de canales).
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.norm1 = ChannelLayerNorm(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.norm2 = ChannelLayerNorm(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.norm1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.norm2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvolutionalNetwork(nn.Module):
    """
    Arquitectura TCN (Temporal Convolutional Network) causal y dilatada pura (Exp017).
    Entrada: tensor (batch, seq_len, input_dim) -> e.g. (batch, 72, 33).
    Salida: tensor (batch, output_dim, 1) -> e.g. (batch, 24, 1).
    """
    def __init__(self, input_dim, output_dim, num_channels=None, kernel_size=3, dropout=0.2):
        super().__init__()
        if num_channels is None:
            num_channels = [48, 48, 48, 48, 48]
            
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.num_channels = num_channels
        self.num_levels = len(num_channels)

        self.tcn = build_tcn_backbone(input_dim, num_channels, kernel_size, dropout)
        self.fc = nn.Linear(num_channels[-1], output_dim)

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim) -> transponer a (batch_size, input_dim, seq_len)
        x_t = x.transpose(1, 2)
        out = self.tcn(x_t)  # (batch_size, num_channels[-1], seq_len)
        # Extraer el último paso temporal de la secuencia de contexto
        last_step = out[:, :, -1]  # (batch_size, num_channels[-1])
        pred = self.fc(last_step)  # (batch_size, output_dim)
        return pred.unsqueeze(2)  # (batch_size, output_dim, 1)


class TCNLSTMModel(nn.Module):
    """
    Arquitectura Híbrida TCN-LSTM (Exp018).
    Entrada supervisada preprocesada: (batch_size, seq_len, input_dim) -> e.g. (batch, 72, 33).
    Salida: (batch_size, output_dim, 1) -> e.g. (batch, 24, 1).
    """
    def __init__(self, input_dim=33, output_dim=24, num_channels=None, kernel_size=3,
                 lstm_hidden=48, lstm_layers=1, dropout=0.2):
        super().__init__()
        if num_channels is None:
            num_channels = [48, 48, 48, 48, 48]
            
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

        # 1. Extractor Convolucional Temporal Causal idéntico a Exp017 (70.032 parámetros)
        self.tcn = build_tcn_backbone(input_dim, num_channels, kernel_size, dropout)

        # 2. Celda Recurrente LSTM unidireccional de 1 capa (18.816 parámetros)
        self.lstm = nn.LSTM(
            input_size=num_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=False,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )

        # 3. Proyección lineal directa (1.176 parámetros)
        self.fc = nn.Linear(lstm_hidden, output_dim)

    def forward(self, x):
        # x: [B, seq_len, input_dim] -> transponer para conv1d: [B, input_dim, seq_len]
        x_t = x.transpose(1, 2)
        feat_conv = self.tcn(x_t)                 # [B, 48, 72]
        feat_seq = feat_conv.transpose(1, 2)      # [B, 72, 48]
        
        lstm_out, (hn, cn) = self.lstm(feat_seq)  # hn: [1, B, 48]
        last_hidden = hn[-1]                      # [B, 48]
        pred = self.fc(last_hidden)               # [B, 24]
        return pred.unsqueeze(-1)                 # [B, 24, 1]


# Alias
TCNModel = TemporalConvolutionalNetwork


class TemporalTransformerEncoder(nn.Module):
    """
    Arquitectura Transformer Encoder Temporal Directo (Exp019).
    Aplica auto-atención temporal global sobre la ventana histórica de L=72 pasos.

    Flujo dimensional:
      x: [B, 72, 33]
      -> Linear(33, 64) -> [B, 72, 64]
      -> PositionalEncoding(64) [sinusoidal fija, buffer no entrenable] -> [B, 72, 64]
      -> TransformerEncoder (2 capas Pre-LN, d_model=64, nhead=4, dim_feedforward=128,
                             dropout=0.2, activation=GELU, norm_first=True, batch_first=True,
                             norm=LayerNorm(64)) -> [B, 72, 64]
      -> Representación del último paso temporal de contexto: z[:, -1, :] -> [B, 64]
      -> Linear(64, 24) -> [B, 24]
      -> Unsqueeze -> [B, 24, 1]

    Parámetros totales: 70.808 (presupuesto homólogo a TCN Exp017 de 71.208 parámetros, Δ = -0.56%).
    """
    def __init__(self, input_dim=33, output_dim=24, d_model=64, nhead=4,
                 num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout

        # 1. Proyección lineal de entrada
        self.input_projection = nn.Linear(input_dim, d_model)

        # 2. Codificación posicional sinusoidal fija (sin parámetros entrenables)
        self.pos_encoder = PositionalEncoding(d_model)

        # 3. Bloques Transformer Encoder (Pre-LN con norm_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            norm_first=True,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

        # 4. Cabezal de proyección directa multihorizonte
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x):
        # x: [B, seq_len, input_dim]
        h = self.input_projection(x)            # [B, seq_len, d_model]
        h = self.pos_encoder(h)                 # [B, seq_len, d_model]
        encoded = self.transformer_encoder(h)   # [B, seq_len, d_model]
        context = encoded[:, -1, :]             # [B, d_model]
        out = self.fc(context)                  # [B, output_dim]
        return out.unsqueeze(-1)                # [B, output_dim, 1]


class AttentionGRUFCN(nn.Module):
    """Combina memoria recurrente atendida y patrones convolucionales históricos.

    Parameters
    ----------
    input_dim, output_dim, hidden_dim, num_layers, attention_dim : int
        Canales de entrada, horizontes, ancho recurrente, capas GRU y atención.
    dropout : float
        Dropout entre capas GRU; no se aplica si solo hay una capa.
    fcn_channels, kernel_sizes : tuple of int
        Anchos y kernels de las tres convoluciones con padding izquierdo.

    Notes
    -----
    Adaptación multistep de la familia Attention-GRU-FCN, no reproducción exacta
    de Chen et al. (2025), DOI 10.1016/j.jhydrol.2025.133221. No hay decoder,
    teacher forcing ni índice de target supuesto. Las dos ramas solo reciben
    historia; la atención recorre todos sus estados GRU. BatchNorm usa todas
    las posiciones históricas del lote durante entrenamiento: causalidad de
    prefijo solo en eval, no certificación de disponibilidad operativa de datos.
    """

    def __init__(self, input_dim=39, output_dim=24, hidden_dim=64,
                 num_layers=2, dropout=0.2, attention_dim=32,
                 fcn_channels=(32, 64, 32), kernel_sizes=(8, 5, 3)):
        super().__init__()
        dimensions = (input_dim, output_dim, hidden_dim, num_layers,
                      attention_dim, *fcn_channels, *kernel_sizes)
        if any(isinstance(value, bool) or not isinstance(value, int)
               or value <= 0 for value in dimensions):
            raise ValueError("Las dimensiones y kernels deben ser enteros positivos")
        if len(fcn_channels) != 3 or len(kernel_sizes) != 3:
            raise ValueError("La FCN requiere tres anchos y tres kernels")
        if not 0 <= dropout < 1:
            raise ValueError("dropout debe estar en [0, 1)")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.receptive_field = 1 + sum(kernel - 1 for kernel in kernel_sizes)
        self.gru = nn.GRU(
            input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim), nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )
        layers = []
        in_channels = input_dim
        for out_channels, kernel in zip(fcn_channels, kernel_sizes):
            layers.extend((
                nn.ConstantPad1d((kernel - 1, 0), 0.0),
                nn.Conv1d(in_channels, out_channels, kernel),
                nn.BatchNorm1d(out_channels), nn.ReLU()
            ))
            in_channels = out_channels
        self.fcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim + fcn_channels[-1], output_dim)

    def forward(self, x, return_weights=False):
        """Genera ``[batch, output_dim, 1]`` desde historia ``[batch, time, input_dim]``.

        Parameters
        ----------
        x : torch.Tensor
            Historia exclusivamente; ninguna observación del horizonte futuro.
        return_weights : bool
            Si es True, devuelve también pesos temporales ``[batch, time]``.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Pronóstico directo y, opcionalmente, pesos de atención normalizados.
        """
        states, _ = self.gru(x)
        weights = torch.softmax(self.attention(states).squeeze(-1), dim=1)
        context = torch.sum(states * weights.unsqueeze(-1), dim=1)
        local_patterns = self.fcn(x.transpose(1, 2)).mean(dim=2)
        forecast = self.fc(torch.cat((context, local_patterns), dim=1)).unsqueeze(-1)
        if return_weights:
            return forecast, weights
        return forecast


class TemporalTransformerEncoderLearnedPooling(nn.Module):
    """
    Arquitectura Transformer Encoder con Pooling Temporal Aprendido (Exp020).
    Mantiene el mismo codificador temporal de Exp019 (2 capas Pre-LN, d_model=64, nhead=4,
    dim_feedforward=128, activation=GELU, LayerNorm final) pero sustituye el readout
    last-token (z[:, -1, :]) por un pooling temporal aprendido mediante una query única
    entrenable (pool_query) de d_model dimensiones inicializada a ceros.

    Flujo dimensional:
      x: [B, 72, 33]
      -> Linear(33, 64) -> [B, 72, 64]
      -> PositionalEncoding(64) [sinusoidal fija, buffer no entrenable] -> [B, 72, 64]
      -> TransformerEncoder (2 capas Pre-LN, norm=LayerNorm(64)) -> [B, 72, 64] (z)
      -> scores = einsum('btd,d->bt', z, pool_query) / sqrt(64) -> [B, 72]
      -> weights = softmax(scores, dim=1) -> [B, 72] (pesos de atención temporal)
      -> context = sum(z * weights.unsqueeze(-1), dim=1) -> [B, 64]
      -> Linear(64, 24) -> [B, 24]
      -> Unsqueeze -> [B, 24, 1]

    Parámetros totales: 70.872 (+64 parámetros respecto a Exp019 de 70.808, Δ = +0.09%).
    """
    def __init__(self, input_dim=33, output_dim=24, d_model=64, nhead=4,
                 num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout

        # 1. Proyección lineal de entrada
        self.input_projection = nn.Linear(input_dim, d_model)

        # 2. Codificación posicional sinusoidal fija (sin parámetros entrenables)
        self.pos_encoder = PositionalEncoding(d_model)

        # 3. Bloques Transformer Encoder (Pre-LN con norm_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            norm_first=True,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

        # 4. Query temporal aprendida para pooling (64 parámetros, inicializada a ceros)
        self.pool_query = nn.Parameter(torch.zeros(d_model))

        # 5. Cabezal de proyección directa multihorizonte
        self.fc = nn.Linear(d_model, output_dim)

    def forward(self, x, return_weights=False):
        # x: [B, seq_len, input_dim]
        h = self.input_projection(x)            # [B, seq_len, d_model]
        h = self.pos_encoder(h)                 # [B, seq_len, d_model]
        encoded = self.transformer_encoder(h)   # [B, seq_len, d_model]

        # Learned temporal pooling
        # scores = einsum('btd,d->bt', encoded, self.pool_query) / sqrt(d)
        scores = torch.einsum('btd,d->bt', encoded, self.pool_query) / math.sqrt(self.d_model)
        weights = torch.softmax(scores, dim=1)  # [B, seq_len]
        context = torch.sum(encoded * weights.unsqueeze(-1), dim=1)  # [B, d_model]

        out = self.fc(context)                  # [B, output_dim]
        out = out.unsqueeze(-1)                 # [B, output_dim, 1]

        if return_weights:
            return out, weights
        return out


# ── C2-010: atención temporal, híbrido paralelo y pérdida relativa ──
# Traslado literal desde el cuaderno; protocolo y pesos científicos sin cambios.
class AdditiveTemporalAttention(nn.Module):
    """Resume estados históricos con atención aditiva independiente.

    Parameters
    ----------
    input_dim, attention_dim : int
        Ancho de estados y ancho de la proyección de atención.
    """

    def __init__(self, input_dim, attention_dim=32):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(input_dim, attention_dim), nn.Tanh(),
            nn.Linear(attention_dim, 1))

    def forward(self, states):
        """Devuelve contexto y pesos temporales.

        Parameters
        ----------
        states : torch.Tensor
            Estados históricos de forma [batch, time, channels].

        Returns
        -------
        tuple of torch.Tensor
            Contexto [batch, channels] y pesos [batch, time].
        """
        weights = torch.softmax(self.score(states).squeeze(-1), dim=1)
        return torch.sum(states * weights.unsqueeze(-1), dim=1), weights


class ParallelAttentionLSTMTCN(nn.Module):
    """Combina LSTM y TCN causales paralelas, ambas con atención temporal.

    Parameters
    ----------
    input_dim, output_dim, hidden_dim, num_layers, attention_dim : int
        Dimensiones de entrada, salida, LSTM y atención.
    tcn_channels : sequence of int
        Tres anchos convolucionales; dilataciones 1, 2 y 4.
    kernel_size : int
        Kernel de las dos convoluciones por bloque residual TCN.
    dropout : float
        Dropout recurrente y convolucional.

    Notes
    -----
    Adaptación reducida inspirada en la familia paralela de Malik et al.
    (DOI 10.1016/j.watres.2025.124632), no réplica TD3S2T/DHuber original.
    No hay atención espacial triple, decoder, futuro observado ni índice
    supuesto del target. Ambas ramas reciben solo la misma historia.
    """

    def __init__(self, input_dim=39, output_dim=24, hidden_dim=64,
                 num_layers=2, dropout=0.2, attention_dim=32,
                 tcn_channels=(32, 32, 32), kernel_size=3):
        super().__init__()
        dimensions = (input_dim, output_dim, hidden_dim, num_layers,
                      attention_dim, kernel_size, *tcn_channels)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in dimensions):
            raise ValueError("Dimensiones enteras positivas obligatorias")
        if len(tcn_channels) != 3 or kernel_size < 2 or not 0 <= dropout < 1:
            raise ValueError("TCN de tres bloques, kernel>=2 y dropout en [0,1)")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (1 + 2 + 4)
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0)
        self.tcn = build_tcn_backbone(
            input_dim, list(tcn_channels), kernel_size, dropout)
        self.lstm_attention = AdditiveTemporalAttention(hidden_dim, attention_dim)
        self.tcn_attention = AdditiveTemporalAttention(tcn_channels[-1], attention_dim)
        self.fc = nn.Linear(hidden_dim + tcn_channels[-1], output_dim)

    def forward(self, x, return_weights=False):
        """Pronostica directamente las 24 horas desde historia exclusivamente.

        Parameters
        ----------
        x : torch.Tensor
            Historia [batch, time, input_dim].
        return_weights : bool
            Devuelve pesos de ambas atenciones si se solicita.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Salida [batch, output_dim, 1], opcionalmente con dos pesos.
        """
        lstm_states, _ = self.lstm(x)
        tcn_states = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        lstm_context, lstm_weights = self.lstm_attention(lstm_states)
        tcn_context, tcn_weights = self.tcn_attention(tcn_states)
        prediction = self.fc(torch.cat((lstm_context, tcn_context), dim=1))
        if return_weights:
            return prediction.unsqueeze(-1), lstm_weights, tcn_weights
        return prediction.unsqueeze(-1)


class RelativeFloodSmoothL1(nn.Module):
    """Receta explícita, simétrica, relativa y ponderada; no DHuber original.

    Parameters
    ----------
    scale_a, min_b : float
        Parámetros Train del MinMaxScaler: s=a*cbrt(Q)+b.
    q95_train, mean_train_pair_weight : float
        Umbral de Train y media fija del peso sobre todos sus pares objetivos.
    beta, high_flow_weight, lead12_weight : float
        Transición SmoothL1 y multiplicadores fijados prospectivamente.

    Notes
    -----
    La inversión cúbica NO se recorta dentro de la pérdida: admite raíces y
    caudales predichos negativos. Su derivada es cero en raíz cero y crece
    cuadráticamente; SmoothL1 no acota todos los gradientes de la red.
    Las etiquetas físicas float64 deciden el umbral estricto sin roundtrip.
    Cálculo del residuo en dtype de la predicción (FP32 en la campaña).
    """

    def __init__(self, scale_a, min_b, q95_train, mean_train_pair_weight,
                 beta=0.15, high_flow_weight=5.0, lead12_weight=3.0):
        super().__init__()
        values = (scale_a, min_b, q95_train, mean_train_pair_weight, beta,
                  high_flow_weight, lead12_weight)
        if not np.isfinite(values).all() or min(
                scale_a, q95_train, mean_train_pair_weight, beta,
                high_flow_weight, lead12_weight) <= 0:
            raise ValueError("Escala, umbral, normalizador y pesos deben ser finitos/positivos")
        self.scale_a = float(scale_a)
        self.min_b = float(min_b)
        self.q95_train = float(q95_train)
        self.mean_train_pair_weight = float(mean_train_pair_weight)
        self.beta = float(beta)
        self.high_flow_weight = float(high_flow_weight)
        lead_weights = torch.ones(24, dtype=torch.float64)
        lead_weights[11] = lead12_weight
        self.register_buffer("lead_weights", lead_weights)

    def inverse_no_clip(self, scaled):
        """Invierte la raíz cúbica sin recorte y conserva autograd.

        Parameters
        ----------
        scaled : torch.Tensor
            Pronóstico en la escala MinMax de la raíz cúbica.

        Returns
        -------
        torch.Tensor
            Caudal físico diferenciable, incluso negativo.
        """
        return ((scaled - self.min_b) / self.scale_a).pow(3)

    def flow_weights(self, raw_physical):
        """Pondera exclusivamente las etiquetas físicas observadas de Train.

        Parameters
        ----------
        raw_physical : torch.Tensor
            Objetivos físicos originales alineados, no invertidos del scaler.

        Returns
        -------
        torch.Tensor
            Peso 5 si Q>Q95Train y 1 en otro caso.
        """
        return torch.where(
            raw_physical > self.q95_train, self.high_flow_weight, 1.0)

    def forward(self, predicted_scaled, raw_physical):
        """Calcula sum(w*v*SmoothL1)/(26*B*media_fija_Train).

        Parameters
        ----------
        predicted_scaled, raw_physical : torch.Tensor
            Predicción escalada y etiquetas físicas de forma [batch, 24].

        Returns
        -------
        torch.Tensor
            Escalar adimensional de pérdida.
        """
        if (predicted_scaled.ndim != 2 or predicted_scaled.shape[1] != 24
                or predicted_scaled.shape != raw_physical.shape
                or predicted_scaled.shape[0] == 0):
            raise ValueError("Pérdida requiere pares no vacíos [batch,24]")
        if (not torch.isfinite(predicted_scaled).all()
                or not torch.isfinite(raw_physical).all()
                ):
            raise FloatingPointError("Predicción/objetivo no finito")
        if (raw_physical < 0).any():
            raise ValueError("Caudal observado negativo")
        actual = raw_physical.to(dtype=predicted_scaled.dtype)
        physical_prediction = self.inverse_no_clip(predicted_scaled)
        denominator = torch.clamp(actual, min=self.q95_train)
        residual = (physical_prediction - actual) / denominator
        if not torch.isfinite(residual).all():
            raise FloatingPointError("Residuo cúbico no finito")
        element_loss = torch.nn.functional.smooth_l1_loss(
            residual, torch.zeros_like(residual), beta=self.beta, reduction="none")
        weights = self.flow_weights(raw_physical).to(dtype=predicted_scaled.dtype)
        lead_weights = self.lead_weights.to(dtype=predicted_scaled.dtype)
        fixed_denominator = (
            float(self.lead_weights.sum()) * predicted_scaled.shape[0]
            * self.mean_train_pair_weight)
        loss = (weights * lead_weights * element_loss).sum() / fixed_denominator
        if not torch.isfinite(loss):
            raise FloatingPointError("Pérdida relativa no finita")
        return loss

