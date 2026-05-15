#!/usr/bin/env python3
"""
Esempio 06: Pipeline di Elaborazione
=====================================
Mostra i componenti della pipeline e come disabilitarli/abilitarli.

Per eseguire:
    python esempi_spacy101/06_pipeline.py
"""

import spacy

print("=" * 70)
print("ESEMPIO 06: Pipeline di Elaborazione")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")

print("\n[1] Componenti della pipeline:")
print("-" * 50)
for name, component in nlp.pipeline:
    print(f"  • {name:12} → {type(component).__name__}")

print(f"\n[2] Nomi dei componenti: {nlp.pipe_names}")
print(f"    Tokenizer: {nlp.tokenizer}")

# Disabilita componenti con with
testo = "Apple is looking at buying U.K. startup for $1 billion"

print("\n[3] Processamento COMPLETO (tutti i componenti):")
doc_completo = nlp(testo)
print(f"    Entità trovate: {len(doc_completo.ents)}")
print(f"    Tags assegnati: {len([t for t in doc_completo if t.tag_ != ''])} token")

print("\n[4] Processamento SOLO tokenizzazione:")
with nlp.select_pipes(disable=["tagger", "parser", "ner", "lemmatizer"]):
    doc_parsiale = nlp(testo)
print(f"    Entità trovate: {len(doc_parsiale.ents)}")

print("\n[5] Aggiungi componente custom alla fine:")

def custom_component(doc):
    print(f"    [CustomComponent] Ho processato {len(doc)} token")
    return doc

# Aggiungi solo se non esiste già
if "custom_component" not in nlp.pipe_names:
    nlp.add_pipe("custom_component", last=True)

doc_custom = nlp(testo)

print("\n" + "=" * 70)
print("ORDINE DELLA PIPELINE:")
print("  1. tokenizer (speciale, non in pipe_names)")
print("  2. tagger    → POS tags")
print("  3. parser    → dipendenze sintattiche")
print("  4. ner       → entità nominate")
print("  5. lemmatizer → forme base")
print("  6. custom    → il tuo componente!")
print("=" * 70)
