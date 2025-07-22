import torch

from src.utils import torch_setup
from src.models.CustomModel import CustomModel
from src.models.CustomHead import CustomHead

def build_model(parameters):
    device = torch_setup.setup(parameters)

    model = CustomModel( parameters=parameters )
    
    head = CustomHead( model.num_features(), parameters )

    model.set_head(head)

    model.to(device) # move the model to GPU
    return model, device


# Get final CNN size from features. Should match with new added classifier
def num_features(model):
    return model.features( torch.randn(1, 3, 400, 300) ).size(1)