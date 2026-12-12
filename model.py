from torch import nn


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


DEFAULT_ARCHITECTURE = "global_average"


def build_model(architecture=DEFAULT_ARCHITECTURE):
    if architecture == "global_average":
        classifier = [nn.AdaptiveAvgPool2d(1), nn.Flatten(start_dim=1),
                      nn.Dropout(p=0.3), nn.Linear(128, 7)]
    elif architecture == "flatten128":
        classifier = [nn.Flatten(), nn.Linear(128 * 6 * 6, 128), nn.ReLU(),
                      nn.Dropout(p=0.3), nn.Linear(128, 7)]
    else:
        raise ValueError(f"Unknown model architecture: {architecture}")
    return nn.Sequential(
        conv_block(1, 32),
        conv_block(32, 64),
        conv_block(64, 128),
        *classifier,
    )


def model_from_checkpoint(checkpoint):
    """Load either classifier, including older checkpoints without metadata."""
    state = checkpoint["model_state_dict"]
    architecture = checkpoint.get("architecture")
    if architecture is None:
        if "4.weight" in state and tuple(state["4.weight"].shape) == (128, 4608):
            architecture = "flatten128"
        elif "6.weight" in state and tuple(state["6.weight"].shape) == (7, 128):
            architecture = "global_average"
        else:
            raise ValueError("Unrecognized checkpoint architecture")
    model = build_model(architecture)
    model.load_state_dict(state)
    return model
