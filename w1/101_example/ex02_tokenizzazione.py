#!/usr/bin/env python3
"""
Esempio 02: Tokenizzazione
==========================
Dalla sezione: Annotazioni Linguistiche → Tokenizzazione

Mostra come spaCy segmenta il testo in token, gestendo eccezioni
come "U.K." (resta un token) e simboli come "$" e "1".

Per eseguire:
    python 101_example/ex02_tokenizzazione.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 02: Tokenizzazione")
print("=" * 60)

nlp = spacy.load("en_core_web_sm")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)

print(f"\nTesto originale: '{testo}'")
print(f"\nToken estratti ({len(doc)}):")
print("-" * 40)
for i, token in enumerate(doc):
    print(f"  [{i:2d}] '{token.text}'")

print("\n" + "=" * 60)
print("OSSERVAZIONI:")
print("  • 'U.K.' resta un token unico (eccezione tokenizer)")
print("  • '$' e '1' sono separati (prefisso/simbolo + numero)")
print("  • 'billion' è un token a sé (suffisso non separa qui)")
print("=" * 60)
