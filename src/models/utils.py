import torch
import torch.nn as nn
import torchvision
import timm as timm
from src.models.CustomHeadEfficientNet import CustomHeadEfficientNet
from src.models.CustomHeadMobilevit import CustomHeadMobilevit

def get_base_model(parameters):
    model = None
    match parameters.model.name:
        case 'mobilevit_s.cvnets_in1k':
          print('***** mobilevit_s.cvnets_in1k **** ')
          model = timm.create_model(parameters.model.name, pretrained=parameters.model.pretrained, num_classes=parameters.model.classes)
        case 'efficientnet_b0':
          print('***** Base model B0 **** ')
          model = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT)
        case 'efficientnet_b1':
          print('***** Base model B1 **** ')
          model = torchvision.models.efficientnet_b1(weights=torchvision.models.EfficientNet_B1_Weights.DEFAULT)
        case 'efficientnet_b2':
          print('***** Base model B2 **** ')
          model = torchvision.models.efficientnet_b2(weights=torchvision.models.EfficientNet_B2_Weights.DEFAULT)
        case 'efficientnet_b3':
          print('***** Base model B3 **** ')
          model = torchvision.models.efficientnet_b3(weights=torchvision.models.EfficientNet_B3_Weights.DEFAULT)
        case 'efficientnet_b4':
          print('***** Base model B4 **** ')
          model = torchvision.models.efficientnet_b4(weights=torchvision.models.EfficientNet_B4_Weights.DEFAULT)
        case 'efficientnet_b5':
          print('***** Base model B5 **** ')
          model = torchvision.models.efficientnet_b5(weights=torchvision.models.EfficientNet_B5_Weights.DEFAULT)
        case 'efficientnet_b6':
          print('***** Base model B6 **** ')
          model = torchvision.models.efficientnet_b6(weights=torchvision.models.EfficientNet_B6_Weights.DEFAULT)
        case 'efficientnet_b7':
          print('***** Base model B7 **** ')
          model = torchvision.models.efficientnet_b7(weights=torchvision.models.EfficientNet_B7_Weights.DEFAULT)
        case _: # Default model
          model = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT)
    return model

def get_head(model, parameters):
    match parameters.model.name:
        case 'mobilevit_s.cvnets_in1k':
          head = CustomHeadMobilevit( model.num_features(), parameters )
        case _: # Default model
          head = CustomHeadEfficientNet( model.num_features(), parameters )
    return head


def get_activation(type):
    activation = None
    match type:
        case 'relu':
          activation = nn.ReLU()
        case 'elu':
          activation = nn.ELU()
        case 'softmax':
          activation = nn.Softmax(dim=1)
        case _: # Default model
          activation = f
    return activation

def get_avgpool(type, avgpool):
    match type:
        case 'AdaptiveMaxPool2d':
          avgpool = nn.AdaptiveMaxPool2d((1, 1))
        case _: # Default model
          avgpool = avgpool
    return avgpool

def f(x):
    return x

class F(torch.nn.Module):
    def __init__(self):
        super(F, self).__init__()

    def forward(self, x):
        return x