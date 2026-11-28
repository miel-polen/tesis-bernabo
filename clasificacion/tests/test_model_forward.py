"""El modelo corre con y sin metadato, y con lotes de un solo grano.

Si la máquina no puede correr convoluciones (ver conv_capable), la prueba se
saltea.
"""

import pytest
import torch

from clasificacion.core.models import get_model


@pytest.mark.parametrize("use_metadata", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_forward_shapes(conv_capable, use_metadata, batch_size):
    if not conv_capable:
        pytest.skip("esta máquina no puede correr conv2d (SIGFPE).")
    num_classes = 5
    model = get_model("resnet50", num_classes, use_metadata=use_metadata,
                      pretrained=False, meta_norm="fixed").eval()
    x = torch.randn(batch_size, 3, 224, 224)
    meta = torch.randn(batch_size)
    with torch.no_grad():
        out = model(x, meta)
    assert out.shape == (batch_size, num_classes)


def test_fixed_meta_norm_batch1_no_batchnorm_crash():
    """FixedStandardize1d funciona con un solo grano en modo entrenamiento; BatchNorm1d no."""
    from clasificacion.core.models import FixedStandardize1d

    fs = FixedStandardize1d(1)
    fs.set_stats([10.0], [2.0])
    fs.train()
    out = fs(torch.tensor([[14.0]]))
    assert abs(float(out) - 2.0) < 1e-3

    bn = torch.nn.BatchNorm1d(1).train()
    with pytest.raises(ValueError):
        bn(torch.tensor([[14.0]]))
