import torch

from src.utils import torch_setup
from src.models.CustomModel import CustomModel
from src.models.utils import get_head

def build_model(parameters):
    device = torch_setup.setup(parameters)

    model = CustomModel( parameters=parameters )
    
    head = get_head( model, parameters )

    model.set_head(head)

    model.to(device) # move the model to GPU
    return model, device
