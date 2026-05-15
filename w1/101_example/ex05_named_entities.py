#!/usr/bin/env python3
"""
Esempio 05: Named Entity Recognition (NER)
=========================================
Dalla sezione: Annotazioni Linguistiche → Named Entities

Estrae entità nominate (ORG, GPE, MONEY) dal testo e mostra
attributi di ogni entità (text, start, end, label).

Per eseguire:
    python 101_example/ex05_named_entities.py
"""

import spacy

print("=" * 70)
print("ESEMPIO 05: Named Entity Recognition (NER)")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)

print(f"\nTesto: '{testo}'\n")
print(f"{'ENTITÀ':15} | {'START':5} | {'END':5} | {'LABEL':8} | {'DESCRIZIONE'}")
print("-" * 70)

for ent in doc.ents:
    desc = spacy.explain(ent.label_)
    print(f"{ent.text:15} | {ent.start:5} | {ent.end:5} | {ent.label_:8} | {desc}")

print("\n" + "=" * 70)
print("ATTIVITÀ DA PROVARE:")
print("  1. Cambia il testo e vedi quali entità vengono rilevate")
print("  2. Prova con nomi di persone (PER) e luoghi (LOC)")
print("  3. Verifica con: doc.ents[0].start_char e .end_char per offset caratteri")
print("=" * 70)
