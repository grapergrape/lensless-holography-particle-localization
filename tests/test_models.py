import hashlib

import pytest
import torch
import torch.nn as nn

from hololoc.models import ARCHITECTURE_NAMES, create_model
from hololoc.train import model_init_seed

# Trainable parameters and the seed-42 initialisation seed of every architecture in the published runs.
REFERENCE = {
    "raw_tiny": (90067, 2088997786284931008),
    "raw_small": (213675, 2663237575609097288),
    "raw_coord": (656475, 648613923233584947),
    "raw_hf_lite": (705291, 1775556835868855444),
}
# sha256 over the ordered "name:shape" entries of the state dict; guards checkpoint compatibility.
STATE_DICT_LAYOUT = {
    "raw_tiny": "4784f2e65c7d7c1c",
    "raw_small": "82d7f70a69db0a6b",
    "raw_coord": "2701e14664f15321",
    "raw_hf_lite": "7d3b69d6eaaa71c1",
}


def layout_digest(model: nn.Module) -> str:
    text = "|".join(f"{name}:{tuple(tensor.shape)}" for name, tensor in model.state_dict().items())
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_architecture_names():
    assert ARCHITECTURE_NAMES == tuple(REFERENCE)


@pytest.mark.parametrize("name", ARCHITECTURE_NAMES)
def test_parameter_count_init_seed_and_layout(name):
    model = create_model(name)
    assert model.count_parameters() == REFERENCE[name][0]
    assert model_init_seed(42, name) == REFERENCE[name][1]
    assert layout_digest(model) == STATE_DICT_LAYOUT[name]


@pytest.mark.parametrize("name", ARCHITECTURE_NAMES)
def test_groupnorm_only_and_output_shape(name):
    model = create_model(name).eval()
    norms = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._NormBase | nn.GroupNorm)]
    assert norms and all(isinstance(module, nn.GroupNorm) and module.num_groups == 8 for module in norms)
    with torch.no_grad():
        assert model(torch.zeros(2, 1, 400, 400)).shape == (2, 3)
        assert model(torch.zeros(2, 1, 64, 96)).shape == (2, 3)


def test_evaluation_does_not_depend_on_the_batch():
    model = create_model("raw_small").eval()
    images = torch.randn(3, 1, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        together = model(images)
        alone = torch.cat([model(image[None]) for image in images])
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-6)


def test_unknown_architecture():
    with pytest.raises(ValueError):
        create_model("resnet")
