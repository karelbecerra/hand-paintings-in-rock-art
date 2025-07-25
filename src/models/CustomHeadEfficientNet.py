import torch.nn as nn

# TODO why this init?
import torch.nn.init as init

# Define the custom head
class CustomHeadEfficientNet(nn.Module):
    def __init__(self, in_features, parameters):
        super(CustomHeadEfficientNet, self).__init__()

        self.bn = nn.BatchNorm1d( num_features=in_features )
        self.linear = nn.Linear( in_features=in_features, out_features=parameters.classifier.out_features )

    def forward(self, x):
        # Block 
        x = self.bn(x)
        x = self.linear(x)
        return x