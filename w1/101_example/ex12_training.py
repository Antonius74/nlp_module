#!/usr/bin/env python3
"""
Esempio 12: Training Base
==========================
Dalla sezione: Training

Simulazione concettuale del training: creazione di dati,
aggiornamento del modello, salvataggio.

NOTA: per training reale usa: spacy train config.cfg ...

Per eseguire:
    python 101_example/ex12_training.py
"""

import spacy
from spacy.training import Example

print("=" * 70)
print("ESEMPIO 12: Training Base")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")

print("\n[1] Dati di training (annotati manualmente):")
train_data = [
    ("Who is Shaka Khan?", {"entities": [(7, 17, "PER")]}),
    ("I like London.", {"entities": [(7, 13, "GPE")]}),
]
for text, annot in train_data:
    print(f"    '{text}' → entità: {annot['entities']}")

print("\n[2] Aggiungi etichette al NER:")
ner = nlp.get_pipe("ner")
for _, annot in train_data:
    for ent in annot["entities"]:
        ner.add_label(ent[2])
print(f"    Etichette NER: {ner.labels}")

print("\n[3] Esegui un passo di training:")
optimizer = nlp.resume_training()
for text, annotations in train_data:
    doc = nlp.make_doc(text)
    example = Example.from_dict(doc, annotations)
    nlp.update([example], sgd=optimizer, drop=0.5)
print("    OK: 1 iterazione completata")

print("\n[4] Test post-training:")
doc_test = nlp("Who is Obama?")
print(f"    '{doc_test.text}' → entità trovate: {len(doc_test.ents)}")
for ent in doc_test.ents:
    print(f"      • {ent.text} ({ent.label_})")

print("\n" + "=" * 70)
print("CONCETTI CHIAVE:")
print("  • Example.from_dict() = coppia (testo, annotazioni)")
print("  • nlp.update() = passo di training con backpropagation")
print("  • resume_training() = prepara optimizer dai pesi attuali")
print("  • drop = dropout: disattiva neuroni per evitare overfitting")
print("=" * 70)
