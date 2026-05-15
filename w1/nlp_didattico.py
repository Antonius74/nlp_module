#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
CORSO INTENSIVO DI ELABORAZIONE DEL LINGUAGGIO NATURALE (NLP):
      Un laboratorio pratico con NLTK e spaCy
================================================================================

IMPORTANTE — INSTALLAZIONE PRELIMINARE
--------------------------------------
Prima di eseguire questo script, apri il terminale e digita:

    pip install nltk spacy
    python -m spacy download it_core_news_md

Poi esegui lo script:

    python nlp_didattico.py

AVVERTENZA DIDATTICA
--------------------
Alcuni moduli di NLTK (WordNet, il PorterStemmer originale e il POS tagger
predefinito) sono ottimizzati per l'inglese. Li useremo su testi inglesi
per mostrare il funzionamento corretto, mentre per l'italiano privilegeremo
spaCy, che è molto più robusto. Questo contrasto è intenzionale: vi insegna
a scegliere l'utensile giusto per il materiale linguistico che analizzate.
"""

import sys

# ==============================================================================
# PASSO ZERO: IMPORTAZIONI E CONFIGURAZIONE AMBIENTE
# ==============================================================================
# Un buon esperimento inizia preparando il laboratorio.
# Scarichiamo le risorse lessicali di NLTK necessarie.
# ==============================================================================

import nltk

RESORSE_NLTK = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger',
                'universal_tagset', 'punkt_tab']
for risorsa in RESORSE_NLTK:
    try:
        nltk.data.find(
            f'tokenizers/{risorsa}' if risorsa.startswith('punkt') else f'corpora/{risorsa}'
        )
    except LookupError:
        nltk.download(risorsa, quiet=True)

# --- Gestione spaCy con messaggio didattico se mancante -------------------------
MODELLO_SPACY = "it_core_news_md"
try:
    import spacy
    nlp = spacy.load(MODELLO_SPACY)
except Exception as e:
    print("\n" + "=" * 70)
    print("  AVVIO DIDATTICO: spaCy non disponibile in questo ambiente")
    print("=" * 70)
    print(f"  Dettaglio tecnico: {e}")
    print("\n  Per seguire la sezione spaCy, installa manualmente:")
    print("      pip install nltk spacy")
    print(f"      python -m spacy download {MODELLO_SPACY}")
    print("  Se possiedi Python 3.14, ti consiglio un ambiente virtuale")
    print("  con Python 3.10-3.12 (es. con conda o venv).\n")
    nlp = None
    spacy = None

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.probability import FreqDist
from nltk.text import Text
from nltk import pos_tag, bigrams, trigrams
from nltk.classify import NaiveBayesClassifier

# Importa spaCy solo se presente, per evitare errori nel resto del file
if spacy is not None:
    from spacy.matcher import Matcher
    from spacy import displacy


# ==============================================================================
# PARTE I — NLTK: GLI STRUMENTI CLASSICI DEL LINGUISTA COMPUTAZIONALE
# ==============================================================================


def sezione_tokenizzazione():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 1: LA TOKENIZZAZIONE
    --------------------------------------------------------------------------
    Il testo non è un oggetto atomico: è una sequenza di simboli separati da
    spazi, segni di punteggiatura e strutture gerarchiche. La tokenizzazione
    è il processo di "frantumazione controllata" che trasforma una stringa
    grezza in unità minime di analisi: i TOKEN.

    Esistono due livelli di tokenizzazione:
      1. Sentence Tokenization: spezza un paragrafo in FRASI.
         Algoritmo sottostante: modelli di classificazione basati su
         abbreviazioni, punteggiatura e maiuscole (Punkt, Kiss & Strunk).
      2. Word Tokenization: spezza una frase in PAROLE.
         Non è banale: "dell'Avvocato" potrebbe diventare ["dell'", "Avvocato"]
         a seconda della strategia adottata.
    --------------------------------------------------------------------------
    """
    paragrafo = (
        "Il gatto salta sul tavolo. La gatta mangia il pesce. "
        "Il cane abbaia al gatto. Che spettacolo!"
    )

    print("\n" + "=" * 70)
    print("1. TOKENIZZAZIONE DI FRASI (sent_tokenize)")
    print("=" * 70)
    frasi = sent_tokenize(paragrafo, language='italian')
    print("Testo grezzo:\n", paragrafo)
    print(f"\nNumero di frasi rilevate: {len(frasi)}")
    for i, frase in enumerate(frasi, 1):
        print(f"  [{i}] {frase}")

    print("\n" + "=" * 70)
    print("2. TOKENIZZATIONE DI PAROLE (word_tokenize)")
    print("=" * 70)
    tokens = word_tokenize(frasi[0], language='italian')
    print(f"Frase scelta: '{frasi[0]}'")
    print(f"Token prodotti ({len(tokens)}):\n  {tokens}")
    print("\n  Osservazione: 'Il' e 'gatto' sono separati;")
    print("  il punto finale è un token a sé stante.")
    return tokens


def sezione_stopwords(tokens_iniziali):
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 2: RIMOZIONE DELLE STOPWORDS
    --------------------------------------------------------------------------
    Nella lingua esistono parole ad ALTA FREQUENZA e BASSO CONTENUTO
    INFORMATIVO: articoli, preposizioni, pronomi. Si chiamano STOPWORDS
    perché, se usate come indici in un motore di ricerca, "fermano"
    la capacità di discriminare tra documenti diversi.

    Concetto chiave: pulizia del segnale.
    Rimuovendo il rumore, gli algoritmi successivi possono concentrarsi
    sulle parole a contenuto semantico denso.
    --------------------------------------------------------------------------
    """
    stop_it = set(stopwords.words('italian'))
    # Aggiungiamo token di punteggiatura che word_tokenize separa
    stop_it.update([",", ".", ";", ":", "!", "?", "'", "''", "``"])

    print("\n" + "=" * 70)
    print("3. RIMOZIONE STOPWORDS")
    print("=" * 70)
    print(f"Prime 20 stopwords italiane in NLTK:\n  {list(stop_it)[:20]}")

    puliti = [w for w in tokens_iniziali if w.lower() not in stop_it and len(w) > 1]
    print(f"\nToken originali: {tokens_iniziali}")
    print(f"Token filtrati:  {puliti}")
    print("\n  Significato: abbiamo eliminato le parole funzionali ('il', 'di')")
    print("  per isolare le unità lessicali portanti.")
    return puliti


def sezione_stemming():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 3: STEMMING
    --------------------------------------------------------------------------
    Lo STEMMING è un'operazione di normalizzazione che tronca le parole alla
    loro radice morfologica, eliminando suffissi flessivi e derivativi.

    Algoritmo classico: Porter Stemmer (Martin Porter, 1980).
    È una cascata di regole euristiche basate sui suffissi inglesi.

    Per l'italiano si preferisce il SnowballStemmer, un progetto successivo
    (Porter 2) che estende le regole a molte lingue.
    --------------------------------------------------------------------------
    """
    esempi_inglese = ["running", "runs", "runner", "easily", "fairly"]
    esempi_italiano = ["correndo", "corse", "corriamo", "alberi", "albero", "alberello"]

    ps = PorterStemmer()
    ss = SnowballStemmer("italian")

    print("\n" + "=" * 70)
    print("4. STEMMING")
    print("=" * 70)
    print("a) PorterStemmer su testo inglese:")
    for w in esempi_inglese:
        print(f"   {w:12} -> {ps.stem(w)}")

    print("\nb) SnowballStemmer su testo italiano:")
    for w in esempi_italiano:
        print(f"   {w:12} -> {ss.stem(w)}")

    print("\n  Nota: lo stemming NON è lemmatizzazione.")
    print("  Produce una radice che può non essere una parola esistente,")
    print("  ma è velocissimo e utilissimo in motori di ricerca.")


def sezione_frequenza():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 4: ANALISI DELLA FREQUENZA (FreqDist)
    --------------------------------------------------------------------------
    La distribuzione delle frequenze segue la legge di Zipf:
    poche parole compaiono moltissime volte, molte parole compaiono raramente.

    FreqDist è un dizionario specializzato che conta le occorrenze
    e offre metodi statistici (most_common, freq, plot).
    --------------------------------------------------------------------------
    """
    testo = (
        "Il gatto salta sul tavolo. Il gatto mangia il pesce. "
        "Il cane abbaia al gatto. Il pesce nuota nell'acqua. "
        "Il tavolo è di legno. Il gatto dorme sul tavolo."
    )
    tokens = word_tokenize(testo, language='italian')
    tokens = [t.lower() for t in tokens if t.isalpha()]

    fdist = FreqDist(tokens)

    print("\n" + "=" * 70)
    print("5. FREQUENZA LESSICALE (FreqDist)")
    print("=" * 70)
    print(f"Testo analizzato: '{testo}'")
    print(f"\nTotale token: {fdist.N()} | Vocabolario: {fdist.B()}")
    print(f"\nTop 5 parole più frequenti:")
    for parola, freq in fdist.most_common(5):
        print(f"   '{parola}': {freq} occorrenze")

    print("\n  Interpretazione: 'il' e 'gatto' dominano il campione.")
    print("  Se rimuovessimo le stopwords, emergerebbero i nomi di contenuto.")


def sezione_concordance():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 5: CONCORDANCE (KWIC)
    --------------------------------------------------------------------------
    La concordanza mostra ogni occorrenza di una parola target
    insieme al suo CONTESTO: è fondamentale per studi di collocazione.

    In NLTK, l'oggetto `Text` wrappa una lista di token.
    --------------------------------------------------------------------------
    """
    testo = (
        "La città è bella. La città nasce sul fiume. "
        "La grande città offre opportunità. Ogni città ha una storia."
    )
    tokens = word_tokenize(testo, language='italian')
    nltk_text = Text(tokens)

    print("\n" + "=" * 70)
    print("6. CONCORDANCE (Key Word In Context)")
    print("=" * 70)
    print("Estrazione delle concordanze per 'città':\n")
    nltk_text.concordance('città', width=50, lines=10)
    print("\n  Osservazione: leggendo le righe sopra, vedete che 'città' si")
    print("  lega spesso a verbi di esistenza e aggettivi qualificativi.")


def sezione_wordnet():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 6: WORDNET
    --------------------------------------------------------------------------
    WordNet è una rete lessicale semantica (Princeton University).
    Organizza le parole in "synset" (insiemi di sinonimi), collegati da
    relazioni iperonimiche (genere-specie) e meronimiche (parte-tutto).

    WordNet di NLTK è principalmente in inglese: lo useremo su una parola
    inglese per esplorarne sinonimi e definizioni.
    --------------------------------------------------------------------------
    """
    print("\n" + "=" * 70)
    print("7. WORDNET (sinonimi e definizioni)")
    print("=" * 70)
    print("Analisi della parola inglese 'city' (città):\n")

    synsets = wordnet.synsets('city')
    print(f"Synset trovati: {len(synsets)}")
    for s in synsets[:3]:
        print(f"\n   ID synset: {s.name()}")
        print(f"   Definizione: {s.definition()}")
        print(f"   Esempi: {s.examples()}")
        sinonimi = [l.name() for l in s.lemmas()]
        print(f"   Sinonimi: {sinonimi}")

    print("\n  Significato per l'espansione del vocabolario: se cerco 'city',")
    print("  posso espanderlo a 'metropolis' o 'town' usando queste relazioni.")


def sezione_pos_tagging():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 7: POS TAGGING
    --------------------------------------------------------------------------
    Il POS tagging assegna a ogni token un'etichetta grammaticale
    (sostantivo, verbo, aggettivo) basandosi su regole morfologiche
    e su modelli statistici (Averaged Perceptron Tagger in NLTK).

    Il tagger di default di NLTK è addestrato su testi inglesi:
    mostriamo il suo uso su una frase inglese, riservando spaCy
    per il tagging avanzato in italiano.
    --------------------------------------------------------------------------
    """
    frase = "The quick brown fox jumps over the lazy dog."
    tokens = word_tokenize(frase)
    taggati = pos_tag(tokens)

    print("\n" + "=" * 70)
    print("8. POS TAGGING (NLTK su testo inglese)")
    print("=" * 70)
    print(f"Frase: '{frase}'\n")
    for token, tag in taggati:
        print(f"   {token:10} -> {tag}")

    print("\n  Legenda Penn Treebank:")
    print("    NN = sostantivo sing. | NNP = nome proprio")
    print("    VB = verbo base       | VBD = verbo passato")
    print("    JJ = aggettivo        | IN = preposizione")
    print("    DT = articolo         | RB = avverbio")
    print("\n  Per l'italiano passeremo a spaCy con schemi universali (NOUN, VERB).")


def sezione_ngrammi():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 8: BIGRAMMI E N-GRAMMI
    --------------------------------------------------------------------------
    La linguistica non è solo sequenze di parole isolate: è una danza di
    COLLOCAZIONI, ossia parole che "amano" apparire insieme più spesso di
    quanto il caso permetterebbe (legge dell'associazione).

    Gli N-grammi sono finestre scorrevoli di lunghezza N.
    I bigrammi (N=2) catturano dipendenze lessicali locali.
    --------------------------------------------------------------------------
    """
    frase = "Il vicolo stretto conduce alla piazza grande e luminosa."
    tokens = word_tokenize(frase, language='italian')

    print("\n" + "=" * 70)
    print("9. BIGRAMMI E TRIGRAMMI")
    print("=" * 70)
    print(f"Frase: '{frase}'\n")
    print("Bigrammi:")
    for b1, b2 in bigrams(tokens):
        print(f"   ('{b1}', '{b2}')")

    print("\nTrigrammi:")
    for t1, t2, t3 in trigrams(tokens):
        print(f"   ('{t1}', '{t2}', '{t3}')")

    print("\n  Applicazione: i bigrammi alimentano i modelli di")
    print("  predizione del testo (tastiere virtuali) e i traduttori.")


def sezione_classificazione():
    """
    --------------------------------------------------------------------------
    TEOREMA PRATICO N. 9: CLASSIFICAZIONE NAIVE BAYES
    --------------------------------------------------------------------------
    Obiettivo: insegnare a una macchina a distinguere categorie di testo
    (es. SPORT vs POLITICA) apprendendo dai dati.

    Modello: Naive Bayes.
    Fondamento (Teorema di Bayes):
        P(Classe | Documento) ∝ P(Classe) * Π P(parola_i | Classe)

    L'aggettivo "Naive" deriva dall'assunzione che le parole siano
    condizionalmente indipendenti tra loro, il che semplifica enormemente
    i calcoli pur mantenendo buone prestazioni su testi.
    --------------------------------------------------------------------------
    """
    sport = [
        ({'gol': True, 'calcio': True, 'partita': True, 'palla': True}, 'sport'),
        ({'corsa': True, 'metri': True, 'atleta': True, 'pista': True}, 'sport'),
        ({'nuoto': True, 'vasca': True, 'stile': True, 'medaglia': True}, 'sport'),
    ]
    politica = [
        ({'governo': True, 'legge': True, 'parlamento': True, 'voto': True}, 'politica'),
        ({'elezioni': True, 'partito': True, 'coalizione': True, 'programma': True}, 'politica'),
        ({'decreto': True, 'senato': True, 'senatore': True, 'riforma': True}, 'politica'),
    ]
    dati = sport + politica

    classificatore = NaiveBayesClassifier.train(dati)

    doc_nuovo = {'pista': True, 'atleta': True, 'corsa': True}
    etichetta = classificatore.classify(doc_nuovo)
    prob = classificatore.prob_classify(doc_nuovo)

    print("\n" + "=" * 70)
    print("10. CLASSIFICAZIONE NAIVE BAYES")
    print("=" * 70)
    print("Feature documento test:", doc_nuovo)
    print(f"Classe predetta: '{etichetta}'")
    print(f"Probabilità 'sport'    : {prob.prob('sport'):.4f}")
    print(f"Probabilità 'politica' : {prob.prob('politica'):.4f}")

    print("\n  Spiegazione:")
    print("  1. Conta occorrenze parole per classe.")
    print("  2. Calcola probabilità con smoothing di Laplace per evitare zeri.")
    print("  3. Moltiplica a priori per probabilità feature: vince il prodotto maggiore.")


# ==============================================================================
# PARTE II — SPACY: L'ANALISI LINGUISTICA PROFONDA E INDUSTRIALE
# ==============================================================================


def sezione_spacy_analisi_completa():
    if nlp is None:
        return
    testo = (
        "La Repubblica Italiana ha approvato una nuova legge sulle energie rinnovabili. "
        "Il Presidente del Consiglio ha annunciato investimenti per 15 miliardi di euro."
    )
    doc = nlp(testo)

    print("\n" + "=" * 70)
    print("11. ANALISI GRAMMATICALE COMPLETA (doc = nlp(text))")
    print("=" * 70)
    print(f"Testo analizzato:\n  {testo}\n")
    print(f"{'TOKEN':<18} {'LEMMA':<15} {'POS':<10} {'TAG':<10} {'DEP':<12} {'TESTA'}")
    print("-" * 80)
    for token in doc:
        if not token.is_space:
            print(f"{token.text:<18} {token.lemma_:<15} {token.pos_:<10} "
                  f"{token.tag_:<10} {token.dep_:<12} {token.head.text}")

    print("\n  Legenda:")
    print("    LEMMA = forma base del dizionario")
    print("    POS   = Part-of-Speech universale (NOUN, VERB, ADJ...)")
    print("    TAG   = Tag morfologico dettagliato per l'italiano")
    print("    DEP   = Relazione sintattica con la testa")


def sezione_spacy_lemmatizzazione():
    if nlp is None:
        return
    frasi = [
        "I bambini fanno i compiti in classe.",
        "Le macchine corrono veloci sull'autostrada.",
        "Abbiamo mangiato una torta deliziosa."
    ]

    print("\n" + "=" * 70)
    print("12. LEMMATIZZAZIONE CONTESTUALE")
    print("=" * 70)
    for frase in frasi:
        doc = nlp(frase)
        print(f"\nFrase: '{frase}'")
        for token in doc:
            if token.pos_ in ('VERB', 'AUX'):
                print(f"   '{token.text}' (POS={token.pos_}) -> lemma = '{token.lemma_}'")

    print("\n  Nota: 'fanno' diventa 'fare', 'mangiato' diventa 'mangiare'.")
    print("  Questo è possibile perché spaCy conosce il paradigma flessivo italiano.")


def sezione_spacy_ner():
    if nlp is None:
        return
    testo = (
        "Apple Inc. ha aperto un nuovo ufficio a Milano il 12 settembre 2023. "
        "Tim Cook ha dichiarato che l'investimento supererà i 50 milioni di euro."
    )
    doc = nlp(testo)

    print("\n" + "=" * 70)
    print("13. NAMED ENTITY RECOGNITION (NER)")
    print("=" * 70)
    print(f"Testo: {testo}\n")
    print(f"{'ENTITÀ':<25} {'ETICHETTA':<12} {'DESCRIZIONE'}")
    print("-" * 70)
    for ent in doc.ents:
        label_desc = spacy.explain(ent.label_) or "entità"
        print(f"{ent.text:<25} {ent.label_:<12} {label_desc}")

    print("\n  Applicazione: estrarre nomi aziende, date, luoghi da documenti.")


def sezione_spacy_dependency():
    if nlp is None:
        return
    testo = "Il professore spiega il parsing alle studentesse."
    doc = nlp(testo)

    print("\n" + "=" * 70)
    print("14. DEPENDENCY PARSING")
    print("=" * 70)
    print(f"Frase: '{testo}'\n")
    for token in doc:
        if not token.is_space:
            figli = [child.text for child in token.children]
            print(f"Token: '{token.text}'")
            print(f"   Testa: '{token.head.text}'  -- Relazione: {token.dep_}")
            print(f"   Figli diretti: {figli if figli else 'nessuno'}")
            print()

    print("  Osservazione: 'spiega' è il nodo ROOT;")
    print("  'professore' è il soggetto (nsubj); 'parsing' è l'oggetto (obj).")


def sezione_spacy_similarita():
    if nlp is None:
        return
    print("\n" + "=" * 70)
    print("15. SIMILARITÀ SEMANTICA")
    print("=" * 70)

    if not nlp.vocab.vectors.size:
        print("[INFO] Il modello non contiene vettori di similarità.")
        print("       Usa 'it_core_news_md' o 'it_core_news_lg'.")
        return

    token1 = nlp("re")[0]
    token2 = nlp("regina")[0]
    token3 = nlp("tavolo")[0]

    print("Confronto semantico tra parole:\n")
    print(f"   Similarità('re', 'regina') = {token1.similarity(token2):.4f}")
    print(f"   Similarità('re', 'tavolo') = {token1.similarity(token3):.4f}")

    frase_a = nlp("Il gatto dorme sul divano.")
    frase_b = nlp("Il felino riposa sul sofà.")
    print(f"\n   Similarità tra frasi:")
    print(f"   '{frase_a.text}'")
    print(f"   '{frase_b.text}'")
    print(f"   Score = {frase_a.similarity(frase_b):.4f}")

    print("\n  Interpretazione: 're' e 'regina' sono vicini perché i loro")
    print("  vettori condividono contesti lessicali simili.")


def sezione_spacy_noun_chunks():
    if nlp is None:
        return
    testo = "Il nuovo ufficio moderno della società tech ha vista sul mare."
    doc = nlp(testo)

    print("\n" + "=" * 70)
    print("16. NOUN CHUNKS (SINTAGMI NOMINALI)")
    print("=" * 70)
    print(f"Testo: '{testo}'\n")
    print("Sintagmi nominali estratti:")
    for chunk in doc.noun_chunks:
        print(f"   - '{chunk.text}' (root: '{chunk.root.text}')")

    print("\n  Applicazione: in un riassunto, questi chunk")
    print("  costituiscono gli attori e gli oggetti principali.")


def sezione_spacy_matcher():
    if nlp is None:
        return
    testo = (
        "Il pacchetto pesa 25 kg e misura 40 cm di lunghezza. "
        "Abbiamo aggiunto 3 l di acqua e 500 g di zucchero."
    )
    doc = nlp(testo)
    matcher = Matcher(nlp.vocab)
    pattern = [
        {"LIKE_NUM": True},
        {"IS_ALPHA": True, "LOWER": {"IN": ["kg", "g", "l", "ml", "cm", "m", "km"]}}
    ]
    matcher.add("UNITA_MISURA", [pattern])

    print("\n" + "=" * 70)
    print("17. MATCHER (Pattern Matching)")
    print("=" * 70)
    print(f"Testo: '{testo}'\n")
    matches = matcher(doc)

    print("Pattern rilevati (numero + unità di misura):")
    for match_id, start, end in matches:
        span = doc[start:end]
        print(f"   Match: '{span.text}' (indici token {start}-{end})")

    print("\n  Nota: 'LIKE_NUM' usa attributi lessicali forniti dal lexer;")
    print("  il Matcher combina logica booleana e sintassi token-level.")


def sezione_spacy_displacy():
    if nlp is None:
        return
    testo = "Marco ha regalato un libro a Maria a Roma."
    doc = nlp(testo)
    html = displacy.render(doc, style="dep", options={"compact": True, "distance": 110}, page=True)

    nome_file = "analisi_dipendenze.html"
    with open(nome_file, "w", encoding="utf-8") as f:
        f.write(html)

    print("\n" + "=" * 70)
    print("18. VISUALIZZAZIONE (DisplaCy)")
    print("=" * 70)
    print(f"Frase analizzata: '{testo}'")
    print(f"\nGrafo dipendenze salvato in: '{nome_file}'")
    print("Apri il file con il browser per osservare l'albero sintattico.")


def sezione_spacy_anonimizzazione():
    if nlp is None:
        return
    testo = (
        "Mario Rossi, nato il 15/04/1985 a Torino, ha contattato "
        "la nostra assistenza. Numero cliente: 339-1234567."
    )
    doc = nlp(testo)

    print("\n" + "=" * 70)
    print("19. DATA ANONYMIZATION")
    print("=" * 70)
    print(f"Testo originale:\n  {testo}\n")

    anon_tokens = []
    i = 0
    while i < len(doc):
        if doc[i].ent_iob_ != 'O':
            label = doc[i].ent_type_
            j = i
            while j < len(doc) and doc[j].ent_type_ == label:
                j += 1
            anon_tokens.append(f"[{label}]")
            i = j
        else:
            anon_tokens.append(doc[i].text)
            i += 1

    testo_anon = " ".join(anon_tokens)
    print(f"Testo anonimizzato:\n  {testo_anon}")
    print("\n  Nota: in un sistema reale, [PER] e [DATE] diventerebbero hash.")


def sezione_spacy_pipeline_custom():
    if nlp is None:
        return
    print("\n" + "=" * 70)
    print("20. PIPELINE CUSTOM")
    print("=" * 70)

    LESSICO_MEDICO = {"paziente", "ospedale", "farmaco", "diagnosi",
                      "terapia", "sintomo", "anamnesi", "dottore"}

    @spacy.Language.component("rilevatore_medico")
    def rilevatore_medico(doc):
        conteggio = sum(1 for token in doc if token.lemma_.lower() in LESSICO_MEDICO)
        doc._.termini_medici = conteggio
        return doc

    from spacy.tokens import Doc
    if not Doc.has_extension("termini_medici"):
        Doc.set_extension("termini_medici", default=0)

    if "rilevatore_medico" not in nlp.pipe_names:
        nlp.add_pipe("rilevatore_medico", last=True)
        print("Componente 'rilevatore_medico' aggiunto alla pipeline.")
    else:
        print("Componente già presente.")

    testo = (
        "Il paziente è stato ricoverato in ospedale con febbre alta. "
        "La diagnosi ha confermato un'infezione respiratoria. "
        "Il dottore ha prescritto il farmaco necessario."
    )
    doc = nlp(testo)

    print(f"\nTesto: '{testo}'")
    print(f"Termini medici rilevati: {doc._.termini_medici}")
    print("\n  Concetto: le pipeline sono catene di montaggio di trasformazioni.")


# ==============================================================================
# FUNZIONE PRINCIPALE DI ORCHESTRAZIONE
# ==============================================================================

def main():
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + "   L A B O R A T O R I O   N L P   -   N L T K   &   S P A C Y   ".center(68) + "║")
    print("║" + "   Dall'analisi simbolica all'intelligenza neurale del testo     ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print("\n")

    # --- NLTK ---
    tokens_demo = sezione_tokenizzazione()
    sezione_stopwords(tokens_demo)
    sezione_stemming()
    sezione_frequenza()
    sezione_concordance()
    sezione_wordnet()
    sezione_pos_tagging()
    sezione_ngrammi()
    sezione_classificazione()

    print("\n")
    print("=" * 70)
    print("  PASSAGGIO A SPAcy — ANALISI NEURALE E INDUSTRIALE")
    print("=" * 70)
    print("\n")

    # --- spaCy ---
    sezione_spacy_analisi_completa()
    sezione_spacy_lemmatizzazione()
    sezione_spacy_ner()
    sezione_spacy_dependency()
    sezione_spacy_similarita()
    sezione_spacy_noun_chunks()
    sezione_spacy_matcher()
    sezione_spacy_displacy()
    sezione_spacy_anonimizzazione()
    sezione_spacy_pipeline_custom()

    print("\n")
    print("=" * 70)
    print("  FINE DEL LABORATORIO")
    print("=" * 70)
    print("  Ricorda: NLTK è il vostro laboratorio di linguistica;")
    print("           spaCy è la vostra fabbrica di applicazioni.")
    print("  Buon studio!")
    print("=" * 70)


if __name__ == "__main__":
    main()
