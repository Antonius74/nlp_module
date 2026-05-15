#!/usr/bin/env python3
"""
Esempio 08: Serializzazione
============================
Salvare e caricare oggetti spaCy: to_bytes, from_bytes, to_disk, from_disk.

Per eseguire:
    python esempi_spacy101/08_serializzazione.py
"""

import spacy
import tempfile
import os

print("=" * 70)
print("ESEMPIO 08: Serializzazione")
print("=" * 70)

nlp = spacy.load("en_core_web_sm")
testo = "I love coffee"
doc = nlp(testo)

# Serializza Doc in bytes
print("\n[1] Serializza Doc in bytes:")
doc_bytes = doc.to_bytes()
print(f"    Dimensione: {len(doc_bytes)} bytes")
print(f"    Primi 50 bytes (hex): {doc_bytes[:50].hex()[:50]}...")

# Ricostruisci Doc (richiede lo stesso vocabolario)
print("\n[2] Ricostruisci Doc dai bytes:")
doc2 = spacy.tokens.Doc(nlp.vocab).from_bytes(doc_bytes)
print(f"    Originale:  '{doc.text}'")
print(f"    Ricostruito:'{doc2.text}'")
print(f"    Uguali? {doc.text == doc2.text} ✓")

# Serializza nlp su disco
print("\n[3] Salva nlp su disco:")
with tempfile.TemporaryDirectory() as tmpdir:
    path = os.path.join(tmpdir, "my_nlp")
    nlp.to_disk(path)
    print(f"    Salvato in: {path}")
    print(f"    File creati: {os.listdir(path)[:5]}...")
    
    # Ricarica
    nlp2 = spacy.load(path)
    print(f"    Modello ricaricato: {nlp2.meta['name']}")
    doc3 = nlp2("Test")
    print(f"    Funziona? '{doc3.text}' → {len(doc3)} token ✓")

print("\n[4] Serializza DocBin (collezione di Doc):")
from spacy.tokens import DocBin

doc_bin = DocBin()
doc_bin.add(doc)
doc_bin.add(nlp("I hate tea"))
bytes_data = doc_bin.to_bytes()
print(f"    DocBin serializzato: {len(bytes_data)} bytes")

# Ricarica DocBin
doc_bin2 = DocBin().from_bytes(bytes_data)
print(f"    Doc recuperati: {len(list(doc_bin2.get_docs(nlp.vocab)))}")

print("\n" + "=" * 70)
print("METODI DI SERIALIZZAZIONE:")
print("  to_bytes()   → serializza in bytes (per rete/database)")
print("  from_bytes() → ricostruisce da bytes")
print("  to_disk()    → salva su filesystem")
print("  from_disk()  → carica da filesystem")
print("  DocBin       → collezione efficiente di Doc per training")
print("=" * 70)
