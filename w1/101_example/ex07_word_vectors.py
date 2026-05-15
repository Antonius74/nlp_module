#!/usr/bin/env python3
"""
Esempio 07: Word Vectors e OOV
=============================
Dalla sezione: Annotazioni Linguistiche → Vettori e Similarità

Mostra has_vector, vector_norm e is_oov per parole comuni
vs una parola inventata.

NOTA: en_core_web_sm NON ha vettori reali (solo tensori).
Usa en_core_web_md per vettori completi.

Per eseguire:
    python 101_example/ex07_word_vectors.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 07: Word Vectors e OOV")
print("=" * 60)

nlp = spacy.load("en_core_web_sm")
tokens = nlp("dog cat banana afskfsd")

print(f"\n{'TOKEN':12} | {'has_vector':10} | {'vector_norm':12} | {'OOV':5}")
print("-" * 50)

for token in tokens:
    print(f"{token.text:12} | {str(token.has_vector):10} | {token.vector_norm:12.4f} | {str(token.is_oov):5}")

print("\n" + "=" * 60)
print("SPIEGAZIONE:")
print("  • has_vector  = True se il modello conosce la parola")
print("  • vector_norm = norma L2 del vettore (0 = non c'è)")
print("  • is_oov      = Out-of-Vocabulary: parola mai vista dal modello")
print("\n  'afskfsd' è inventata → is_oov=True, norm=0.0")
print("\n  NOTA: en_core_web_sm ha SOLO tensori contestuali.")
print("  Per vettori reali usa: python -m spacy download en_core_web_md")
print("=" * 60)
