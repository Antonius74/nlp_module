#!/usr/bin/env python3
"""
Esempio 10: Vocabolario, Hash e Lexeme
======================================
Dalla sezione: Vocabolario, Hash e Lexeme

Esplora il vocabolario condiviso di spaCy: StringStore, hash,
e proprietà dei Lexeme (parola senza contesto).

Per eseguire:
    python 101_example/ex10_vocabolario.py
"""

import spacy

print("=" * 70)
print("ESEMPIO 10: Vocabolario, Hash e Lexeme")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")

# Hash di una parola
print("\n[1] StringStore: da stringa a hash e viceversa:")
parola = "coffee"
hash_val = nlp.vocab.strings[parola]
print(f"    '{parola}' → hash = {hash_val}")
print(f"    hash {hash_val} → stringa = '{nlp.vocab.strings[hash_val]}'")

# Lexeme (tipo di parola senza contesto)
print("\n[2] Proprietà del Lexeme 'coffee':")
lex = nlp.vocab["coffee"]
print(f"    text:      {lex.text}")
print(f"    orth:      {lex.orth} (hash)")
print(f"    shape:     {lex.shape_}")
print(f"    prefix:    {lex.prefix_}")
print(f"    suffix:    {lex.suffix_}")
print(f"    is_alpha:  {lex.is_alpha}")
print(f"    is_digit:  {lex.is_digit}")

# Verifica condivisione vocabolario
print("\n[3] Il vocabolario è condiviso tra i Doc:")
doc1 = nlp("I love coffee")
doc2 = nlp("Coffee is great")
print(f"    doc1 vocab == doc2 vocab? {doc1.vocab is doc2.vocab}")

print("\n" + "=" * 70)
print("CONCETTO CHIAVE:")
print("  • spaCy 'parla' in hash per risparmiare memoria")
print("  • StringStore è una tabella lookup bidirezionale")
print("  • Lexeme = tipo di parola | Token = istanza in contesto")
print("=" * 70)
