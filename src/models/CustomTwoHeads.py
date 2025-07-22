import torch.nn as nn
from src.models.utils import get_activation, f

# TODO why this init?
import torch.nn.init as init

# Define the custom head
class CustomTwoHeads(nn.Module):
    def __init__(self, in_features, parameters):
        super(CustomTwoHeads, self).__init__()

        # Block 1
        #self.linear1 = nn.Linear( in_features=num_features, out_features=parameters.classifier.block1.output )
        #self.activation1 = get_activation( parameters.classifier.block1.activation )

        # Block 2
        #self.bn2 = nn.BatchNorm1d( num_features=parameters.classifier.block1.output )
        #self.linear2 = nn.Linear( in_features=parameters.classifier.block1.output, out_features=parameters.classifier.block2.output )
        self.bn2 = nn.BatchNorm1d( num_features=in_features )
        self.classification = nn.Linear( in_features=in_features, out_features=parameters.classifier.block2.output )
        self.regression = nn.Linear( in_features=in_features, out_features=1)


    def forward(self, x):
        # Block 1
        #x = self.linear1(x)
        #x = self.activation1(x)
   
        # Block 2
        x = self.bn2(x)
        x_classification = self.classification(x)
        x_regression = self.regression(x)
        return x_classification, x_regression
