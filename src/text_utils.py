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
import re
import nltk

class TextUtils:
    """Classe utilitária para limpeza e processamento de textos jurídicos."""
    _spacy_models = {}

    @staticmethod
    def filter_special_characters(txt: str, change_to: str = "") -> str:
        """Remove caracteres especiais de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto filtrado.
        """
        return re.sub(r"[^\w\s]", change_to, txt)

    @staticmethod
    def filter_spaces(txt: str, change_to: str = " ") -> str:
        """Remove espaços excessivos e caracteres de controle.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição para espaços.

        Returns:
            str: Texto filtrado.
        """
        txt_limpo = re.sub(r"[\x00-\x1F]+", "", txt)
        return re.sub(r"\s+", change_to, txt_limpo).strip()

    @staticmethod
    def filter_numbers(txt: str, change_to: str = "") -> str:
        """Remove números de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem números.
        """
        return re.sub(r"\d", change_to, txt)

    @staticmethod
    def filter_links(txt: str, change_to: str = "") -> str:
        """Remove links de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem links.
        """
        pattern = r"""
            (?:https?://|www\.)
            \S+
        """
        return re.sub(pattern, change_to, txt, flags=re.VERBOSE)

    @staticmethod
    def filter_email(txt: str, change_to: str = "") -> str:
        """Remove e-mails de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem e-mails.
        """
        pattern = r"""
            (?:mailto:)?
            [\w.+-]+
            @
            [\w-]+
            (?:\.[\w-]+)+
        """
        return re.sub(pattern, change_to, txt, flags=re.VERBOSE)

    @staticmethod
    def filter_cnpj(txt: str, change_to: str = "") -> str:
        """Remove CNPJs de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem CNPJs.
        """
        pattern = r"""
            \bcnpj(?:/mf)?
            (?:\s+sob)?
            (?:\s+(?:n\S*|numero))?
            \s*:?\s*
            \d{2,3}\.?\d{3}\.?\d{3}/?
            \d{4}-?\d{2}\b
            |
            \b\d{2,3}\.?\d{3}\.?
            \d{3}/\d{4}-\d{2}\b
        """
        return re.sub(pattern, change_to, txt, flags=re.VERBOSE | re.IGNORECASE)

    @staticmethod
    def filter_cpf(txt: str, change_to: str = "") -> str:
        """Remove CPFs de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem CPFs.
        """
        pattern = r"\bcpf(?:/mf)?(?:\s+sob)?(?:\s+(?:n\S*|numero))?\s*:?\s*\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b|\b\d{3}\.?\d{3}\.?\d{3}-\d{2}\b"
        return re.sub(pattern, change_to, txt, flags=re.IGNORECASE)

    @staticmethod
    def filter_rg(txt: str, change_to: str = "") -> str:
        """Remove RGs de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem RGs.
        """
        pattern = r"""
            \brg\b
            (?:\s+(?:n\S*|numero))?
            \s*:?\s*
            \d{4,14}\b
        """
        return re.sub(pattern, change_to, txt, flags=re.IGNORECASE | re.VERBOSE)

    @staticmethod
    def filter_cep(txt: str, change_to: str = "") -> str:
        """Remove CEPs de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem CEPs.
        """
        pattern = r"""
            \bcep\b
            (?:\s+(?:n\S*|numero))?
            \s*:?\s*
            \d{5}-?\d{3}\b
            |
            \b\d{5}-\d{3}\b
        """
        return re.sub(pattern, change_to, txt, flags=re.IGNORECASE | re.VERBOSE)

    @staticmethod
    def filter_oab(txt: str, change_to: str = "") -> str:
        """Remove OABs de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem OABs.
        """
        pattern = r"""
            \boab\b
            \s*[/\-]?\s*
            [a-z]{2}
            \s*
            (?:
                \d{1,3}(?:[.\s]?\d{3})+
                |
                \d{4,12}
            )\b
        """
        return re.sub(pattern, change_to, txt, flags=re.IGNORECASE | re.VERBOSE)

    @staticmethod
    def filter_telefone(txt: str, change_to: str = "") -> str:
        """Remove números de telefone de uma string.

        Args:
            txt (str): Texto original.
            change_to (str): Caractere de substituição.

        Returns:
            str: Texto sem telefones.
        """
        pattern = r"""
            (?:(?<=\s)|^)
            \(?\d{2}\)?
            [-\s.]*
            (?:9[-\s.]?)?
            \d{4}[-.\s]?\d{4}
            (?=(?:\s|[.,;:)]|$))
            |
            (?:(?<=\s)|^)9\d{4}
            [-.\s]?\d{4}
            (?=(?:\s|[.,;:)]|$))
            |
            (?:(?<=\s)|^)9\d{8}
            (?=(?:\s|[.,;:)]|$))
        """

        return re.sub(pattern, change_to, txt, flags=re.VERBOSE)

    @staticmethod
    def remove_stopwords(txt: str, language: str = "portuguese") -> str:
        """Remove stopwords de uma string.

        Args:
            txt (str): Texto original.
            language (str): Idioma das stopwords.

        Returns:
            str: Texto sem stopwords.
        
        Raises:
            RuntimeError: Se o recurso NLTK não estiver presente.
        """
        try:
            from nltk.corpus import stopwords
            stopwords.words(language)
        except LookupError:
            raise RuntimeError(
                f"Recurso NLTK 'stopwords' para '{language}' ausente. "
                f"Por favor, execute: python -m nltk.downloader stopwords"
            )
        
        stopwords_set = set(stopwords.words(language))
        tokens = txt.split()
        filtered_tokens = [word for word in tokens if word not in stopwords_set]
        return " ".join(filtered_tokens)

    @staticmethod
    def remove_html(txt: str) -> str:
        """Remove tags HTML de uma string.

        Args:
            txt (str): Texto original.

        Returns:
            str: Texto sem tags HTML.
        
        Raises:
            ImportError: Se BeautifulSoup não estiver instalado.
        """
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("BeautifulSoup é necessário.")
        
        soup = BeautifulSoup(txt, 'html.parser')
        return soup.get_text()

    @staticmethod
    def lemmatize(txt: str, core: str = 'pt_core_news_sm') -> str:
        """Lematiza palavras em uma string.

        Args:
            txt (str): Texto original.
            core (str): Nome do modelo SpaCy.

        Returns:
            str: Texto lematizado.

        Raises:
            OSError: Se o modelo SpaCy não for encontrado.
        """
        if core not in TextUtils._spacy_models:
            try:
                import spacy
                TextUtils._spacy_models[core] = spacy.load(core)
            except OSError:
                raise OSError(
                    f"Modelo SpaCy '{core}' não encontrado. "
                    f"Execute: python -m spacy download {core}"
                )
        
        nlp = TextUtils._spacy_models[core]
        doc = nlp(txt)
        return " ".join([token.lemma_.lower() for token in doc])

    @staticmethod
    def stemming(txt: str, stem_language: str = "portuguese") -> str:
        """Deriva palavras em uma string (stemming).

        Args:
            txt (str): Texto original.
            stem_language (str): Idioma para o stemmer.

        Returns:
            str: Texto com stemming aplicado.
        """

        try:
            from nltk.stem.snowball import SnowballStemmer
        except ImportError:
            raise ImportError("NLTK é necessário.")

        stemmer_pt = SnowballStemmer(stem_language)
    
        words = txt.split()
        stemmed_words = [stemmer_pt.stem(word) for word in words]
        return " ".join(stemmed_words)

    @staticmethod
    def tokenize(txt: str) -> list[str]:
        """Tokeniza uma string.

        Args:
            txt (str): Texto original.

        Returns:
            list[str]: Lista de tokens.

        Raises:
            RuntimeError: Se o recurso 'punkt' do NLTK não estiver presente.
        """
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            raise RuntimeError(
                "Recurso NLTK 'punkt' ausente. "
                "Por favor, execute: python -m nltk.downloader punkt"
            )
        return nltk.word_tokenize(txt)
    
    @staticmethod
    def normalizacao_hibrida(txt: str, core: str = "pt_core_news_sm", stem_language: str = "portuguese") -> list[str]:
        """Executa normalização híbrida (Lematização + Stemming seletivo).

        Args:
            txt (str): Texto original.
            core (str): Modelo SpaCy.
            stem_language (str): Idioma do stemmer NLTK.

        Returns:
            list[str]: Lista de tokens processados.
        """
        if core not in TextUtils._spacy_models:
            try:
                import spacy
                TextUtils._spacy_models[core] = spacy.load(core)
            except OSError:
                raise OSError(f"Modelo SpaCy '{core}' não encontrado. Execute: python -m spacy download {core}")
        
        try:
            from nltk.stem.snowball import SnowballStemmer
        except ImportError:
            raise ImportError("NLTK é necessário.")

        nlp = TextUtils._spacy_models[core]
        doc = nlp(txt)
        stemmer_pt = SnowballStemmer(stem_language)
        
        tokens_final = []
        
        for token in doc:
            if token.is_punct or token.is_space:
                continue
                
            lema = token.lemma_.lower()
            
            if token.pos_ in ["VERB", "AUX", "ADV"]:
                token_processado = stemmer_pt.stem(lema)
            else:
                token_processado = lema

            if len(token_processado) >= 2:
                tokens_final.append(token_processado)
                
        return tokens_final