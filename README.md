# Berna Lib

Biblioteca desenvolvida pelo TJGO (Diretoria de Inteligência Artificial, Ciência de Dados e Estatística). Este pacote oferece ferramentas robustas para pré-processamento de texto e cálculo de similaridade textual, essenciais para processamento de linguagem natural (NLP) e preparação de dados para LLMs.

---

## Instalação

```bash
pip install berna-tjgo-diacde-lib
```

## Dependências e Recursos Necessários

Alguns métodos dependem de recursos externos do NLTK e modelos do SpaCy. Certifique-se de realizar os downloads abaixo para garantir o pleno funcionamento:

```bash
# Necessário para tokenização e remoção de stopwords
python -m nltk.downloader punkt stopwords

# Necessário para lematização e normalização híbrida
python -m spacy download pt_core_news_sm
```

---

## Módulo de Pré-Processamento

A classe `ProcessLinked` adota um padrão *Builder*, permitindo criar pipelines de limpeza e transformação de forma encadeada.

### Exemplo: Limpeza e Normalização para NLP

```python
from src.preprocess import ProcessLinked

documento_sujo = """
<p>O réu estava <b>correndo</b> risco de vida na comarca de Goiânia.</p>
"""

# Monta o pipeline
pipeline_nlp = (
    ProcessLinked()
    .remove_html()
    .filter_spaces()
    .lower()
    .normalizar_hibrido()
)

# Processa e obtém tokens
tokens = pipeline_nlp.as_tokens(documento_sujo)
print(tokens)
```

### Exemplo: Anonimização de Dados (LGPD)

```python
from src.preprocess import ProcessLinked

peticao = "O autor João, CPF 123.456.789-00, liga no (62) 99999-9999."

# Define a receita de anonimização
anonimizador = (
    ProcessLinked()
    .filter_cpf(change_to="[CPF_OCULTO]")
    .filter_telefone(change_to="[TEL_OCULTO]")
)

print(anonimizador.as_str(peticao))
# Saída: O autor João, CPF [CPF_OCULTO], liga no [TEL_OCULTO].
```

---

## Módulo de Cálculo de Similaridade

A classe `Berna` facilita a comparação de similaridade entre duas strings utilizando métricas consagradas.

### Exemplo de Uso:

```python
from src.berna import Berna

doc1 = "O réu foi absolvido"
doc2 = "O réu foi condenado"

calc = Berna(doc1, doc2)

print(f"Similaridade de Cosseno: {calc.cosseno:.2f}%")
print(f"Similaridade de Jaccard: {calc.jaccard:.2f}%")
```

---

## Licença

Este projeto está licenciado sob a Licença Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).
Para mais informações, consulte o arquivo [LICENSE](./LICENSE).
