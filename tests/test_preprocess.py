import pytest
from ..preprocess import ProcessLinked

def test_pipeline_workflow():
    documento_sujo = """
    <p>O réu não trabalhou, agindo rapidamente de forma prejudicial.</p>
    Marcador_Pagina_12
    """

    pipeline = (
        ProcessLinked()
        .remove_html()
        .filter_spaces()
        .lower()
        .normalizar_hibrido()
    )

    tokens = pipeline.as_tokens(documento_sujo)
    
    assert isinstance(tokens, list)
    assert len(tokens) > 0
    # Simple check to ensure common words exist
    assert "trabalh" in tokens or "agir" in tokens
