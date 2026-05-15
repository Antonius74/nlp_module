#!/usr/bin/env python3
"""
Esempio 03: POS Tagging e Dipendenze
====================================
Dalla sezione: Annotazioni Linguistiche → POS Tagging e Dipendenze

Mostra attributi linguistici completi: lemma, POS, tag, dipendenza,
shape, is_alpha, is_stop.

Per eseguire:
    python 101_example/ex03_pos_tagging.py
"""

import spacy

print("=" * 85)
print("ESEMPIO 03: POS Tagging e Dipendenze Sintattiche")
print("=" * 85)

nlp = spacy.load("en_core_web_sm")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)

print(f"\nTesto: '{testo}'\n")
print(f"{'TOKEN':12} | {'LEMMA':8} | {'POS':6} | {'TAG':6} | {'DEP':10} | {'SHAPE':8} | {'ALPHA':5} | {'STOP':5}")
print("-" * 85)

for token in doc:
    print(f"{token.text:12} | {token.lemma_:8} | {token.pos_:6} | {token.tag_:6} | {token.dep_:10} | {token.shape_:8} | {str(token.is_alpha):5} | {str(token.is_stop):5}")

print("\n" + "=" * 85)
print("SPIEGAZIONE:")
print("  LEMMA   = forma base del dizionario")
print("  POS     = part-of-speech universale (PROPN, VERB, NOUN...)")
print("  TAG     = tag morfologico dettagliato (NNP, VBZ, VBG...)")
print("  DEP     = relazione sintattica (nsubj, ROOT, dobj...)")
print("  SHAPE   = pattern di maiuscole/punteggiatura (Xxxxx, xxxx...)")
print("  ALPHA   = True se tutto alfabetico")
print("  STOP    = True se è una stopword")
print("=" * 85)
