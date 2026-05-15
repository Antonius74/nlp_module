#!/usr/bin/env python3
"""
Esempio 11: Serializzazione
==========================
Dalla sezione: Serializzazione

Salvare e caricare oggetti spaCy: to_bytes, from_bytes,
to_disk, from_disk.

Per eseguire:
    python 101_example/ex11_serializzazione.py
"""

import spacy
import tempfile
import os

print("=" * 60)
print("ESEMPIO 11: Serializzazione")
print("=" * 60)

nlp = spacy.load("en_core_web_sm")
doc = nlp("I love coffee")

# Doc → bytes
print("\n[1] Doc to_bytes():")
doc_bytes = doc.to_bytes()
print(f"    Dimensione: {len(doc_bytes)} bytes")

# bytes → Doc
print("\n[2] Doc from_bytes():")
doc2 = spacy.tokens.Doc(nlp.vocab).from_bytes(doc_bytes)
print(f"    Originale:  '{doc.text}'")
print(f"    Ricostruito:'{doc2.text}'")

# nlp → disco
print("\n[3] nlp to_disk() e from_disk():")
with tempfile.TemporaryDirectory() as tmpdir:
    path = os.path.join(tmpdir, "my_nlp")
    nlp.to_disk(path)
    print(f"    Salvato in: {path}")
    print(f"    File: {os.listdir(path)[:3]}...")
    
    nlp2 = spacy.load(path)
    doc3 = nlp2("Test works!")
    print(f"    Ricaricato OK: '{doc3.text}'")

print("\n" + "=" * 60)
print("SERIALIZZAZIONE SPAcy:")
print("  to_bytes()    → byte string (per rete/database)")
print("  from_bytes()  → ricostruisce oggetto")
print("  to_disk()     → salva su filesystem")
print("  from_disk()   → carica da filesystem")
print("=" * 60)
