import numpy as np
import torch
from sklearn.utils import compute_class_weight
from torch.utils.data import Dataset

from src.dataloader.reader import read_dataset, one_hot_shot, gray_image_to_3channel_numpy_array

def filter_bysegment_age(metadata, segment):
    # Extract age and sex
    ages = metadata[:, 1].astype(int)  # assuming column 1 = age in months

    segment_data = []
    segment_sex = []
    segment_age = []

    age_mask = (ages >= segment.min) & (ages <= segment.max)
    indices = np.where(age_mask)[0]
    segment_data.append(metadata[indices, 0])  # data column
    segment_age.append(metadata[indices, 1])  # age column
    segment_sex.append(metadata[indices, 2])  # sex column

    # Concatenate the balanced segment arrays
    data = np.concatenate(segment_data, axis=0)
    age = np.concatenate(segment_age, axis=0)
    sex = np.concatenate(segment_sex, axis=0)
    return data, age, sex

def filter_bysegment(data, metadata, filter):
    # Extract age and sex
    ages = metadata[:, 1].astype(int)  # assuming column 1 = age in months

    segment_data = []
    segment_metadata = []

    # First, find the smallest segment size
    segment_sizes = []
    for segment in filter.segments.values():
        age_mask = (ages >= segment.min) & (ages <= segment.max)
        segment_sizes.append(np.sum(age_mask))
    min_size = min(segment_sizes)
    min_size = min(min_size,filter.samples)

    # Then, for each segment, randomly sample min_size examples
    for segment in filter.segments.values():
        age_mask = (ages >= segment.min) & (ages <= segment.max)
        indices = np.where(age_mask)[0]
        rng = np.random.default_rng(filter.seed)
        #print("Indices: ", indices)
        sampled_indices = rng.choice(indices, size=min_size, replace=False)
    
        segment_data.append(data[sampled_indices])
        segment_metadata.append(metadata[sampled_indices, 2])  # sex column

    # Concatenate the balanced segment arrays
    data = np.concatenate(segment_data, axis=0)
    metadata = np.concatenate(segment_metadata, axis=0)
    return data, metadata


class BoneAgeDataLoader(Dataset):
    def __init__(self, data_file, parameters=None, transform=None, filtered=False, filter=None):
        self.parameters = parameters
        self.transform = transform

        data, metadata = read_dataset(data_file=data_file)

        if(filtered):
            data, metadata = filter_bysegment(data, metadata, filter)
        else:
            # get sex column (column 2 of the metadata array)
            metadata = metadata[:, 2]

        # get sex column (column 2 of the metadata array)
        #metadata = metadata[:, 2]   

        # num_classes (2) : male and female
        num_classes = 2

        self.alpha = None
        if parameters and parameters.loss and parameters.loss.type == 'CategoricalFocalCrossentropy':
            if getattr(parameters.loss, 'alpha', None):
                self.alpha = parameters.loss.alpha
            else:
                class_weights = compute_class_weight('balanced', classes=np.unique(metadata), y=metadata)
                self.alpha = class_weights / np.sum(class_weights)
                parameters.loss.alpha = self.alpha

        #metadata = nn.array(metadata, dtype=nn.int16)
        t_to_tensor = torch.tensor(metadata.astype(np.float16)) #to_tensor(metadata)

        self.metadata = one_hot_shot(t_to_tensor, num_classes=num_classes)

        # Convert to 3 channel image (RGB or 3 gray identical images) if it's only 1 channel
        self.data = data if data.shape[3] == 3 else gray_image_to_3channel_numpy_array(data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        image = self.data[item]
        if self.transform:
            image = self.transform(image, self.parameters)
        return image, self.metadata[item]
