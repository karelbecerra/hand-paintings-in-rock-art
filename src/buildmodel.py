
from torchsummary import  summary
from src.utils import torch_setup
from src.models.CustomModel import CustomModel
from src.models.CustomHead import CustomHead
from src.models.CustomTwoHeads import CustomTwoHeads

def build_model(parameters):
    device = torch_setup.setup(parameters)
    
    # Create the base model or main model
    model = CustomModel( parameters=parameters )
    
    # Create the head of the model
    head = CustomTwoHeads( model.num_features(), parameters )
    
    # Set the head of the model
    model.set_head(head)

    # move the model to GPU
    model.to(device) 
    return model, device