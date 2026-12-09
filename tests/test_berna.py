import pytest
from ..berna import Berna

def test_berna_similarity():
    b = Berna("O réu foi absolvido", "O réu foi condenado")
    assert isinstance(b.jaccard, float)
    assert isinstance(b.cosseno, float)
    assert 0 <= b.jaccard <= 100
    assert 0 <= b.cosseno <= 100

def test_berna_invalid_input():
    with pytest.raises(ValueError):
        Berna("", "texto")
