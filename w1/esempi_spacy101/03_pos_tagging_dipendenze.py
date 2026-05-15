#!/usr/bin/env python3
"""
Esempio 03: POS Tagging e Dipendenze
====================================
Mostra attributi linguistici: lemma, POS tag, dipendenza sintattica.

Per eseguire:
    python esempi_spacy101/03_pos_tagging_dipendenze.py
"""

import spacy

print("=" * 80)
print("ESEMPIO 03: POS Tagging e Dipendenze Sintattiche")
print("=" * 80)

nlp = spacy.load("en_core_web_sm")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)

print(f"\nTesto: '{testo}'\n")
print(f"{'TOKEN':12} | {'LEMMA':8} | {'POS':6} | {'TAG':6} | {'DEP':10} | {'TESTA':10}")
print("-" * 80)

for token in doc:
    print(f"{token.text:12} | {token.lemma_:8} | {token.pos_:6} | {token.tag_:6} | {token.dep_:10} | {token.head.text:10}")

print("\n" + "=" * 80)
print("SPIEGAZIONE COLONNE:")
print("  TOKEN = forma originale | LEMMA = forma base")
print("  POS   = part-of-speech universale (PROPN, VERB, NOUN...)")
print("  TAG   = tag morfologico dettagliato (NNP, VBZ, VBG...)")
print("  DEP   = relazione sintattica (nsubj, ROOT, dobj, prep...)")
print("  TESTA = token genitore sintattico")
print("=" * 80)

# Esempio spacy.explain()
print("\n[Bonus] Significato dei tag:")
for tag in ["NNP", "VBZ", "VBG", "dobj", "nsubj"]:
    print(f"  {tag:6} = {spacy.explain(tag)}")
