import torch
import torch.nn as nn
import torchvision

def build_r3d18(num_classes: int, freeze_stem_and_layer1: bool = True):
    weights = torchvision.models.video.R3D_18_Weights.KINETICS400_V1
    model = torchvision.models.video.r3d_18(weights=weights)

    if freeze_stem_and_layer1:
        for p in model.stem.parameters():
            p.requires_grad = False
        for p in model.layer1.parameters():
            p.requires_grad = False

    in_feats = model.fc.in_features
    model.fc = nn.Linear(in_feats, num_classes)
    return model

def load_weights(model, weights_path: str, map_location=None):
    state = torch.load(weights_path, map_location=map_location)
    model.load_state_dict(state)
    return model
