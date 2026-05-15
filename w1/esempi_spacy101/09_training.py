#!/usr/bin/env python3
"""
Esempio 09: Training e Configurazione
======================================
Introduzione al training in spaCy: config, componenti, ciclo di vita.

Per eseguire:
    python esempi_spacy101/09_training.py

NOTA: Questo è un esempio concettuale. Per il training vero e proprio
usa: spacy train config.cfg --output ./output
"""

import spacy
from spacy.training import Example

print("=" * 70)
print("ESEMPIO 09: Training e Configurazione")
print("=" * 70)

# Carica un modello base
print("\n[1] Caricamento modello base:")
nlp = spacy.load("en_core_web_sm")
print(f"    Pipeline: {nlp.pipe_names}")

# Crea dati di training (annotati)
print("\n[2] Creazione esempi di training:")
train_data = [
    ("Who is Shaka Khan?", {"entities": [(7, 17, "PER")]}),
    ("I like London.", {"entities": [(7, 13, "GPE")]}),
]

print(f"    Esempi creati: {len(train_data)}")
for text, annot in train_data:
    print(f"      '{text}' → entità: {annot['entities']}")

# Disabilita altri componenti durante il training del NER
print("\n[3] Aggiornamento del componente NER:")
ner = nlp.get_pipe("ner")

# Aggiungi le etichette
for _, annotations in train_data:
    for ent in annotations.get("entities", []):
        ner.add_label(ent[2])

print(f"    Etichette NER disponibili: {ner.labels}")

# Simula un passo di training (solo dimostrativo)
print("\n[4] Simulazione passo di training:")
optimizer = nlp.resume_training()

for text, annotations in train_data:
    doc = nlp.make_doc(text)
    example = Example.from_dict(doc, annotations)
    nlp.update([example], sgd=optimizer, drop=0.5)

print("    Training step completato (1 iterazione dimostrativa)")

# Salva il modello aggiornato (opzionale)
print("\n[5] Salvataggio modello aggiornato:")
import tempfile
with tempfile.TemporaryDirectory() as tmpdir:
    nlp.to_disk(tmpdir)
    print(f"    Modello salvato in: {tmpdir}")
    
    # Verifica ricaricamento
    nlp2 = spacy.load(tmpdir)
    doc = nlp2("Who is Obama?")
    print(f"    Test ricaricamento: '{doc.text}' → {len(doc.ents)} entità")

print("\n" + "=" * 70)
print("CONCETTI CHIAVE:")
print("  • Training = aggiornamento pesi tramite backpropagation")
print("  • Config.cfg = 'single source of truth' per training e runtime")
print("  • Example = coppia (testo grezzo, annotazioni di riferimento)")
print("  • nlp.update() = esegue un passo di training")
print("  • spacy train = CLI per training completo con config")
print("=" * 70)
