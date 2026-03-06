class MultiModalPAD(nn.Module):
    def __init__(self):
        self.spatial_net = CNN_Backbone()  # Для анализа фото
        self.temporal_net = LSTM_Backbone() # Для анализа видео
        self.freq_net = SpectralNet()       # Для спектрального анализа
        self.fusion_layer = nn.Linear(3, 1) # Слой для объединения решений

    def forward(self, frame, sequence, freq_data):
        out1 = self.spatial_net(frame)      # Оценка по пространственным признакам
        out2 = self.temporal_net(sequence)  # Оценка по временным признакам
        out3 = self.freq_net(freq_data)     # Оценка по спектральным признакам
        combined = torch.cat([out1, out2, out3], dim=1)
        final_decision = self.fusion_layer(combined) # Финальное решение
        return final_decision