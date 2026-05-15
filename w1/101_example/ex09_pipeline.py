#!/usr/bin/env python3
"""
Esempio 09: Pipeline di Elaborazione
=====================================
Dalla sezione: Pipeline di Elaborazione

Mostra i componenti della pipeline, come disabilitarli,
e come aggiungere un componente custom.

Per eseguire:
    python 101_example/ex09_pipeline.py
"""

import spacy

print("=" * 70)
print("ESEMPIO 09: Pipeline di Elaborazione")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")

print("\n[1] Componenti della pipeline:")
print("-" * 45)
for name, component in nlp.pipeline:
    print(f"  {name:12} → {type(component).__name__}")

print(f"\n[2] nlp.pipe_names = {nlp.pipe_names}")
print(f"    Tokenizer (speciale): {type(nlp.tokenizer).__name__}")

# Test con pipeline completa
testo = "Apple is looking at buying U.K. startup for $1 billion"

print("\n[3] Pipeline COMPLETA:")
doc = nlp(testo)
print(f"    Token: {len(doc)} | Entità: {len(doc.ents)} | Sostantivi: {len([t for t in doc if t.pos_=='NOUN'])}")

print("\n[4] Pipeline con NER e parser disabilitati:")
with nlp.select_pipes(disable=["ner", "parser"]):
    doc2 = nlp(testo)
print(f"    Entità con parser disabilitato: {len(doc2.ents)} (dovrebbe essere 0)")

print("\n" + "=" * 70)
print("CONCLUSIONE: il tokenizer è speciale (non in pipe_names).")
print("Gli altri componenti si passano il Doc come staffetta.")
print("=" * 70)
