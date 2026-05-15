#!/usr/bin/env python3
"""
Esempio 02: Tokenizzazione
==========================
Mostra come spaCy segmenta il testo in token (parole, punteggiatura).

Per eseguire:
    python esempi_spacy101/02_tokenizzazione.py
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
print("  • 'U.K.' resta un unico token (abbreviazione protetta)")
print("  • '$' e '1' sono token separati")
print("  • Il tokenizzatore gestisce eccezioni, prefissi, suffissi, infissi")
print("=" * 60)
