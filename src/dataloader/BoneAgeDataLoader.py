import numpy as np
import torch
import torch.nn as nn
from sklearn.utils import compute_class_weight
from torch.utils.data import Dataset

from src.dataloader.reader import read_dataset, one_hot_shot, gray_image_to_3channel_numpy_array

class BoneAgeDataLoader(Dataset):
    def __init__(self, data_file, parameters=None, transform=None):
        self.parameters = parameters
        self.transform = transform

        data, metadata = read_dataset(data_file=data_file)

        # get sex column (column 2 of the metadata array)
        metadata_age = metadata[:, 1].astype(np.float32)
        metadata_sex = metadata[:, 2].astype(np.float32)
        metadata_age = np.expand_dims(metadata_age, axis=1)

        # num_classes (2) : male and female
        num_classes = 2

        self.alpha = None
        if parameters and parameters.loss and parameters.loss.age.type == 'CategoricalFocalCrossentropy':
            if getattr(parameters.loss, 'alpha', None):
                self.alpha = parameters.loss.alpha
            else:
                class_weights = compute_class_weight('balanced', classes=np.unique(metadata_sex), y=metadata_sex)
                self.alpha = class_weights / np.sum(class_weights)
                parameters.loss.alpha = self.alpha

        #metadata = nn.array(metadata, dtype=nn.int16)
        metadata_sex_to_tensor = torch.tensor(metadata_sex) #to_tensor(metadata)
        metadata_age_to_tensor = torch.tensor(metadata_age) #to_tensor(metadata)

        self.metadata_sex = one_hot_shot(metadata_sex_to_tensor, num_classes=num_classes)
        self.metadata_age = metadata_age_to_tensor

        # Convert to 3 channel image (RGB or 3 gray identical images) if it's only 1 channel
        self.data = data if data.shape[3] == 3 else gray_image_to_3channel_numpy_array(data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        image = self.data[item]
        if self.transform:
            image = self.transform(image, self.parameters)
        return image, self.metadata_sex[item], self.metadata_age[item]
