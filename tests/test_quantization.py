import lignax

from rhizome_starter.models import Classifier
from rhizome_starter.quantize import prepare


def test_plan_only_converts_projection():
    model = lignax.convert(prepare(Classifier()))
    assert isinstance(model.features.weight, lignax.QArray)
    assert model.features.weight.logical_shape == (16, 48)
    assert not isinstance(model.head.weight, lignax.QArray)
