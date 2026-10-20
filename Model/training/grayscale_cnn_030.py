"""Compatibility names for inherited infrastructure; the model is task CNN033.

No ConvNeXt/timm module or weights are imported. New architecture/checkpoint
schemas make old Nano models ineligible for strict restoration.
"""
from task_cnn_033 import TaskCNN033, TaskCNNConfig, MODEL_SCHEMA
GrayscaleCNN030 = TaskCNN033
GrayCNNConfig = TaskCNNConfig
