#!/usr/bin/env python3
"""
Esempio 07: Vocabolario, Hash e Lexeme
======================================
Esplora il vocabolario condiviso di spaCy: StringStore, Lexeme, hash.

Per eseguire:
    python esempi_spacy101/07_vocabolario.py
"""

import spacy

print("=" * 70)
print("ESEMPIO 07: Vocabolario, Hash e Lexeme")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")

# Hash di una parola
print("\n[1] Hash di stringhe nel StringStore:")
parola = "coffee"
hash_val = nlp.vocab.strings[parola]
print(f"    '{parola}' → hash = {hash_val}")

# Inverso: da hash a stringa
print(f"\n    Da hash {hash_val} → stringa = '{nlp.vocab.strings[hash_val]}'")

# Lexeme (tipo di parola senza contesto)
print("\n[2] Proprietà del Lexeme 'coffee':")
lexeme = nlp.vocab["coffee"]
print(f"    Text:      {lexeme.text}")
print(f"    Orth:      {lexeme.orth} (hash)")
print(f"    Shape:     {lexeme.shape_}")
print(f"    Prefix:    {lexeme.prefix_}")
print(f"    Suffix:    {lexeme.suffix_}")
print(f"    is_alpha:  {lexeme.is_alpha}")
print(f"    is_digit:  {lexeme.is_digit}")
print(f"    is_stop:   {lexeme.is_stop}")

# Verifica: lo stesso hash in due Doc diversi
print("\n[3] Condivisione del vocabolario:")
doc1 = nlp("I love coffee")
doc2 = nlp("Coffee is great")

hash1 = doc1.vocab.strings["coffee"]
hash2 = doc2.vocab.strings["coffee"]
print(f"    Hash 'coffee' in doc1: {hash1}")
print(f"    Hash 'coffee' in doc2: {hash2}")
print(f"    Sono uguali? {hash1 == hash2} ✓")

print("\n" + "=" * 70)
print("CONCETTO CHIAVE:")
print("  • spaCy codifica le stringhe in hash per risparmiare memoria")
print("  • Il Vocab è condiviso tra tutti i Doc")
print("  • Lexeme = tipo di parola senza contesto (no POS, no dep)")
print("  • Token = istanza di una parola IN CONTESTO")
print("=" * 70)
