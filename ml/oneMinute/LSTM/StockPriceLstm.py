import torch.nn as nn
from ml.configuration.FullModelInfo import FullModelInfo


class StockPriceLstm(nn.Module):
    def __init__(
            self,
            model_info: FullModelInfo,
    ):
        super().__init__()
        configuration = model_info.model_configuration

        #TODO: use configuration instead of hardcoded parameters
        input_size = 1
        output_size = 1
        dropout = 0

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=configuration.hidden_size,
            num_layers=configuration.num_layers,
            dropout=dropout,
            batch_first=True
        )
        self.fc = nn.Linear(configuration.hidden_size, output_size)

        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out.view(-1)
