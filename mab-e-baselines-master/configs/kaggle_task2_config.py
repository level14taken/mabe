from easydict import EasyDict
from copy import deepcopy

kaggle_task2_config = {
    "seed": 42,
    "val_size": 0.2,
    "split_videos": True,
    "normalize": True,
    "past_frames": 100,
    "future_frames": 100,
    "frame_gap": 2,
    "architecture": "conv_1D",
    "architecture_parameters": EasyDict({"conv_size": 5}),
    "batch_size": 128,
    "learning_rate": 1e-4,
    "dropout_rate": 0.5,
    "layer_channels": (128, 64, 32),
    "linear_probe_epochs": 5,
    "epochs": 20,
    "augment": True
}

kaggle_task2_config = EasyDict(kaggle_task2_config)
