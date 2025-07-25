import torch
import torch.nn as nn

from src.models.CategoricalFocalCrossentropy import CategoricalFocalCrossentropy
from src.models.FocalLoss import FocalLoss

def get_loss_functions(parameters):
    return get_loss_function(parameters.loss.sex), get_loss_function(parameters.loss.age)

def get_optimizer(model, parameters):
    result = None
    match parameters.optimizer.type:
        case 'adamw':
          print('***** ADAM W **** ')
          result = torch.optim.AdamW(model.parameters(), lr=parameters.initial_lr, weight_decay=parameters.optimizer.weight_decay)
        case _: # Default model
          print('***** ADAM **** ')
          result = torch.optim.Adam(model.parameters(), lr=parameters.initial_lr)
    return result

def get_loss_function(loss):
    result = None
    match loss.type:
        case 'FocalLoss':
          print('***** FocalLoss **** ')
          result = FocalLoss(alpha=loss.alpha, gamma=loss.gamma).cuda()
        case 'MSELoss':
          result = nn.MSELoss()
        case 'CategoricalFocalCrossentropy':
          print('***** CategoricalFocalCrossentropy **** ')
          result = CategoricalFocalCrossentropy(alpha=loss.alpha, gamma=loss.gamma, reduction=loss.reduction)
        case _: # Default model
          print('***** CrossEntropyLoss **** ')
          result = torch.nn.CrossEntropyLoss()
    return result

