import time
import torch

from src.utils.tools import average
from src.utils.statusbar import print_status_bar
from src.models.CategoricalAccuracy import CategoricalAccuracy
from src.utils import train

def validate(device, model, metrics, valid_loader, parameters):
    loss_list, accuracy_list = [], []
    criterion_sex, criterion_age = train.get_loss_functions(parameters)
    categorical_accuracy = CategoricalAccuracy()
    with torch.no_grad():
        model.eval()
        start_time = time.time()
        for j, data in enumerate(valid_loader):
            x, sex_target, age_target = data
            x = x.to(device)
            sex_target = sex_target.to(device)
            age_target = age_target.to(device)
            sex_output, age_output = model(x)

            # loss
            # loss combine
            loss_sex = criterion_sex(sex_output, sex_target)
            loss_age = criterion_age(age_output, age_target)
            loss = parameters.loss.sex.weight * loss_sex + parameters.loss.age.weight * loss_age

            loss_list.append(loss.item())

            # accuracy
            accuracy = categorical_accuracy(sex_output, sex_target)
            accuracy_list.append(accuracy.item())
            tmp_average = [average(loss_list)]
            print_status_bar(j+1, len(valid_loader), tmp_average, elapsed_time=time.time() - start_time, epoch=None, epochs=parameters.epochs)

        metrics['loss'].append( average(loss_list) )
        metrics['accuracy'].append( average(accuracy_list) )
        return metrics
