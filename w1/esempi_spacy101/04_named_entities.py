#!/usr/bin/env python3
"""
Esempio 04: Named Entity Recognition (NER)
==========================================
Estrazione di entità nominate: persone, aziende, luoghi, valori monetari.

Per eseguire:
    python esempi_spacy101/04_named_entities.py
"""

import spacy

print("=" * 70)
print("ESEMPIO 04: Named Entity Recognition (NER)")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)

print(f"\nTesto: '{testo}'\n")
print(f"{'ENTITÀ':15} | {'INIZIO':6} | {'FINE':6} | {'LABEL':8} | {'DESCRIZIONE'}")
print("-" * 70)

for ent in doc.ents:
    desc = spacy.explain(ent.label_)
    print(f"{ent.text:15} | {ent.start:6} | {ent.end:6} | {ent.label_:8} | {desc}")

print("\n" + "=" * 70)
print("TIPOLOGIE DI ENTITÀ RICONOSCIUTE:")
print("  ORG   = Organizzazioni (aziende, agenzie)")
print("  GPE   = Entità geopolitiche (paesi, città)")
print("  MONEY = Valori monetari")
print("  PER   = Persone")
print("  LOC   = Luoghi non geopolitici")
print("=" * 70)
