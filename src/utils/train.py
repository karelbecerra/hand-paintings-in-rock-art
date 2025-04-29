import torch
from src.models.CategoricalFocalCrossentropy import CategoricalFocalCrossentropy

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

def get_loss_function(parameters):
    result = None
    match parameters.loss.type:
        case 'CategoricalFocalCrossentropy':
          print('***** CategoricalFocalCrossentropy **** ')
          result = CategoricalFocalCrossentropy(alpha=parameters.loss.alpha, gamma=parameters.loss.gamma, reduction=parameters.loss.reduction)
        case _: # Default model
          print('***** CrossEntropyLoss **** ')
          result = torch.nn.CrossEntropyLoss()
    return result

