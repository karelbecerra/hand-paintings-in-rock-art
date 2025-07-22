import time, torch

from src.utils.statusbar import print_status_bar
from src.utils.tools import average
from src.validate import validate
from src.models.CategoricalAccuracy import CategoricalAccuracy
from src.utils.warmup_cosine_decay import lr_warmup_cosine_decay, adjust_learning_rate

from src.utils import trace, modelfile, tools, train

def train_model(parameters, model, device, train_loader, valid_loader, train_dataset_size):

    optimizer = train.get_optimizer(model, parameters)

    criterion_sex, criterion_age = train.get_loss_functions(parameters)
    categorical_accuracy = CategoricalAccuracy()

    batches = train_dataset_size//parameters.batch
    start_epoch, min_loss, metrics_train, metrics_valid = modelfile.init_metrics(parameters=parameters)  

    tools.print_separator()
    for epoch in range(start_epoch, parameters.epochs):
        model.train()
        loss_list, accuracy_list= [], []

        start_time = time.time()
        for i, data in enumerate(train_loader):
            if getattr(parameters, 'warmup', None):
               new_lr, _ = lr_warmup_cosine_decay(epoch=epoch, parameters=parameters)
               adjust_learning_rate(optimizer, init_lr=new_lr)

            x, sex_target, age_target = data
            x = x.to(device)
            sex_target = sex_target.to(device)
            age_target = age_target.to(device)

            # inference      
            sex_output, age_output = model(x)

            # accuracy
            accuracy = categorical_accuracy(sex_output, sex_target)
            accuracy_list.append(accuracy.item())

            # loss combine
            loss_sex = criterion_sex(sex_output, sex_target)
            loss_age = criterion_age(age_output, age_target)
            loss = parameters.loss.sex.weight * loss_sex + parameters.loss.age.weight * loss_age

            loss_list.append(loss.item())
            loss.backward()

            # weights update 
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            print_status_bar( i + 1, batches, loss=[loss.item()], elapsed_time = time.time() - start_time, epoch=epoch, epochs=parameters.epochs)

        # train (metrics)
        metrics_train['loss'].append( average(loss_list) )
        metrics_train['accuracy'].append( average(accuracy_list) )

        # validate (metrics)
        metrics_valid = validate(device=device, model=model, metrics=metrics_valid, valid_loader=valid_loader, parameters=parameters)

        # save trace metrics
        trace.trace(parameters=parameters, epoch=epoch, metrics_train=metrics_train, metrics_valid=metrics_valid )

        # save latest and best model
        min_loss = modelfile.save_model(parameters=parameters, epoch=epoch, min_loss=min_loss, metrics_train=metrics_train, metrics_valid=metrics_valid, model=model)

    return model
