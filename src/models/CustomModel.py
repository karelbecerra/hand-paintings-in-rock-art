import torch
import torch.nn as nn
from src.models. utils import get_base_model

class CustomModel(nn.Module):
    def __init__( self, parameters ):
        super(CustomModel, self).__init__()

        self.params = parameters
        model = get_base_model(parameters)
        self.model = model

    def basemodel(self):
        return self.model
  
    # Get final CNN size from features. Should match with new added classifier
    def num_features(self):
      return self.model.features( torch.randn(1, 3, 400, 300) ).size(1) if self.params.model.source == 'torchvision' else self.model.num_features
    
    def set_head(self, head):
        # Set the head of the model
        if self.params.model.source == 'torchvision':
            # For torchvision models, we need to replace the classifier
            self.model.classifier = head
        else:
            # For other models, we need to replace the head
            self.model.head = head

    def forward(self, x):
        return self.model(x)
