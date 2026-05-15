#!/usr/bin/env python3
"""
Esempio 04: spacy.explain()
===========================
Dalla sezione: Annotazioni Linguistiche → Comprendere i tag

Mostra come usare spacy.explain() per decifrare tag e etichette
morfologiche e sintattiche.

Per eseguire:
    python 101_example/ex04_spacy_explain.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 04: spacy.explain()")
print("=" * 60)

print("\n[1] Spiegazione dei tag POS:")
tags_pos = ["VBZ", "VBG", "NNP", "NN", "CD", "SYM"]
for tag in tags_pos:
    print(f"    {tag:6} = {spacy.explain(tag)}")

print("\n[2] Spiegazione delle dipendenze sintattiche:")
deps = ["nsubj", "aux", "ROOT", "prep", "pcomp", "compound", "dobj", "quantmod", "pobj"]
for dep in deps:
    print(f"    {dep:10} = {spacy.explain(dep)}")

print("\n[3] Spiegazione etichette NER:")
ner_labels = ["ORG", "GPE", "MONEY", "PER", "LOC"]
for lab in ner_labels:
    print(f"    {lab:6} = {spacy.explain(lab)}")

print("\n" + "=" * 60)
print("CONCLUSIONE: spacy.explain() è il tuo dizionario integrato")
print("per decifrare tag e etichette in qualsiasi lingua.")
print("=" * 60)
