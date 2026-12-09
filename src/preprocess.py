"""
Created on Sun Jul 21 09:54:07 2024

@authors:
    Antonio Pires
    Milton Ávila
    João Gabriel
    Wesley Oliveira

@license:
Este projeto está licenciado sob a Licença Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0). Você pode compartilhar, adaptar e construir sobre o material, desde que atribua crédito apropriado, não use o material para fins comerciais e distribua suas contribuições sob a mesma licença.
Para mais informações, consulte o arquivo [LICENSE](./LICENSE).
"""
from typing import Self, Callable, Any

from .text_utils import TextUtils

class ProcessLinked:
    """Pipeline de processamento de texto utilizando um padrão fluido.

    Attributes:
        _steps (list[tuple[Callable, dict[str, Any]]]): Lista de passos do processamento.
    """
    def __init__(self) -> Self:
        """Inicializa o pipeline de processamento."""
        self._steps: list[tuple[Callable, dict[str, Any]]] = []

    def filter_special_characters(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar caracteres especiais."""
        self._add_step(TextUtils.filter_special_characters, change_to=change_to)
        return self

    def filter_spaces(self, change_to: str = " ") -> Self:
        """Adiciona passo para filtrar espaços."""
        self._add_step(TextUtils.filter_spaces, change_to=change_to)
        return self
    
    def lower(self) -> Self:
        """Adiciona passo para converter para minúsculas."""
        self._add_step(str.lower)
        return self
    
    def normalizar_hibrido(self, core: str = "pt_core_news_sm", stem_language: str = "portuguese") -> Self:
        """Adiciona passo de normalização híbrida."""
        self._add_step(TextUtils.normalizacao_hibrida, core=core, stem_language=stem_language)
        return self

    def filter_numbers(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar números."""
        self._add_step(TextUtils.filter_numbers, change_to=change_to)
        return self

    def filter_links(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar links."""
        self._add_step(TextUtils.filter_links, change_to=change_to)
        return self

    def filter_email(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar e-mails."""
        self._add_step(TextUtils.filter_email, change_to=change_to)
        return self

    def filter_cnpj(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar CNPJs."""
        self._add_step(TextUtils.filter_cnpj, change_to=change_to)
        return self

    def filter_cpf(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar CPFs."""
        self._add_step(TextUtils.filter_cpf, change_to=change_to)
        return self

    def filter_rg(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar RGs."""
        self._add_step(TextUtils.filter_rg, change_to=change_to)
        return self

    def filter_cep(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar CEPs."""
        self._add_step(TextUtils.filter_cep, change_to=change_to)
        return self

    def filter_oab(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar OABs."""
        self._add_step(TextUtils.filter_oab, change_to=change_to)
        return self

    def filter_telefone(self, change_to: str = "") -> Self:
        """Adiciona passo para filtrar telefones."""
        self._add_step(TextUtils.filter_telefone, change_to=change_to)
        return self

    def remove_stopwords(self, language: str = "portuguese") -> Self:
        """Adiciona passo para remover stopwords."""
        self._add_step(TextUtils.remove_stopwords, language=language)
        return self

    def remove_html(self) -> Self:
        """Adiciona passo para remover tags HTML."""
        self._add_step(TextUtils.remove_html)
        return self

    def lemmatize(self, core: str = "pt_core_news_sm") -> Self:
        """Adiciona passo de lematização."""
        self._add_step(TextUtils.lemmatize, core=core)
        return self

    def stemming(self) -> Self:
        """Adiciona passo de stemming."""
        self._add_step(TextUtils.stemming)
        return self

    def as_tokens(self, txt: str) -> list[str]:
        """Executa o pipeline e retorna uma lista de tokens.

        Args:
            txt (str): Texto a ser processado.

        Returns:
            list[str]: Tokens resultantes.
        """
        resultado = self._process(txt)
        if isinstance(resultado, list):
            return resultado
        return TextUtils.tokenize(resultado)

    def as_str(self, txt: str) -> str:
        """Executa o pipeline e retorna uma string.

        Args:
            txt (str): Texto a ser processado.

        Returns:
            str: Resultado processado como string.
        """
        resultado = self._process(txt)
        if isinstance(resultado, list):
            return " ".join(resultado)
        return resultado

    def _process(self, txt: str) -> Any:
        """Processa o texto através de todos os passos definidos.

        Args:
            txt (str): Texto a ser processado.

        Returns:
            Any: Resultado do processamento.
        """
        for proc, kwargs in self._steps:
            txt = proc(txt, **kwargs)
        return txt

    def _add_step(self, fn: Callable, **kwargs):
        """Adiciona um passo ao pipeline.

        Args:
            fn (Callable): Função de processamento.
            **kwargs: Argumentos adicionais para a função.
        """
        self._steps.append((fn, kwargs))

if __name__ == "__main__":
    documento_sujo = """
    <p>O réu não trabalhou, agindo rapidamente de forma prejudicial.</p>
    Marcador_Pagina_12
    """

    pipeline_juridico = (
        ProcessLinked()
        .remove_html()
        .filter_spaces()
        .lower()
        .normalizar_hibrido()
    )

    tokens_processados = pipeline_juridico.as_tokens(documento_sujo)
    print(tokens_processados)