{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = [
    (pkgs.python3.withPackages (ps: with ps; [
      beautifulsoup4
      spacy
      nltk
      pytest
    ]))
  ];

  shellHook = ''
    echo "BERNA Lib development environment loaded."
    echo "Note: To download NLTK data or SpaCy models, run:"
    echo "  python -m nltk.downloader punkt stopwords"
    echo "  python -m spacy download pt_core_news_sm"
  '';
}
