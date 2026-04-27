import torch.nn as nn

# TODO why this init?
import torch.nn.init as init

# Define the custom head
class CustomHeadMobilevit(nn.Module):
    def __init__(self, in_features, parameters):
        super(CustomHeadMobilevit, self).__init__()

        # Block 1
        self.adaptive = nn.AdaptiveAvgPool2d(1)
        #self.dropout = nn.Dropout(parameters.classifier.dropout) if parameters.classifier.dropout is not None else None
        self.linear2 = nn.Linear(in_features, parameters.classifier.out_features)

    def forward(self, x):
        x = self.adaptive(x)   # [B, C, H, W] -> [B, C, 1, 1]
        x = x.flatten(1)  # [B, C, 1, 1] -> [B, C]

        #if self.dropout is not None:
        #    x = self.dropout(x)
        
        x = self.linear2(x)
        
        return x
