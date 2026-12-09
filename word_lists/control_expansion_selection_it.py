"""
Curated selection for the IT control expansion (~70 → ~300).

Source pools (both corpus-derived, see screen_control_candidates.py and
corpus_lemma_pool_it.csv):
  - the 29 concrete-noun survivors of the hand-picked candidate screen
  - the corpus lemma pool (min doc-freq >= 100 in every 1959+ epoch)

Selection logic (the a-priori part — final arbiter is the placebo/LOO vetting
after definitions land):
  KEEP   referentially stable content words: calendar terms, numbers,
         institutional roles, buildings/places, document/text nouns,
         neutral abstract nouns, monosemous content verbs, physical adjectives.
  DROP   doctrinal/spiritual vocabulary, social-doctrine field (target-
         adjacent), Vatican-II-era shifted terms (dialogo, pastorale, laico,
         ministero, comunicazione, ecumenico...), papal-rhetoric metaphor
         magnets (luce, cammino, frutto, seme, gregge, chiave, fuoco...),
         polysemous light verbs (dare, fare, prendere, mettere...),
         adverb homographs (ora, ancora, spesso), OCR/foreign junk.

Validated + merged by finalize_control_expansion.py.
"""

SELECTION: dict[str, str] = {
    # ── calendar / time ──
    **{m: "calendar" for m in (
        "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre "
        "ottobre novembre dicembre lunedì martedì mercoledì giovedì venerdì "
        "sabato domenica").split()},
    **{w: "time" for w in ("periodo data fase tappa secolo età stagione "
                           "ritmo epoca").split()},

    # ── numbers / measure ──
    **{w: "number" for w in "cinque dieci mille terzo quarto".split()},

    # ── places / buildings ──
    **{w: "place" for w in (
        "basilica cappella cattedrale tomba aula sala piazza ospedale "
        "università quartiere territorio zona continente monte santuario "
        "tribunale cattedra ingresso").split()},

    # ── geography (stable referents) ──
    **{w: "geo" for w in "roma italia francia europa america africa "
                         "milano oriente".split()},

    # ── documents / text / media ──
    **{w: "text" for w in (
        "lettera pagina testo documento giornale stampa radio televisione "
        "codice formula frase capitolo commento pubblicazione poesia musica "
        "lettura").split()},

    # ── roles / people (institutional, stable referents) ──
    **{w: "role" for w in (
        "medico insegnante docente studente alunno direttore giudice "
        "segretario collega ospite artista dottore genitore ragazzo bambino "
        "adulto anziano abitante prete parroco vescovo arcivescovo cardinale "
        "maestro autore presidente francese tedesco").split()},

    # ── institutions (referent-stable) ──
    **{w: "institution" for w in "diocesi provincia regione "
                                 "federazione repubblica".split()},

    # ── everyday nouns ──
    **{w: "everyday" for w in (
        "cibo cena gioco viaggio riposo premio debito testa sogno lacrima "
        "fame malattia arma rete onda peso altezza").split()},

    # ── neutral abstract nouns ──
    **{w: "abstract" for w in (
        "motivo occasione circostanza argomento studio arte origine punto "
        "grado somma prova pensiero vantaggio beneficio danno effetto "
        "pericolo errore dubbio difficoltà vicenda opinione giudizio memoria "
        "uso forma norma decreto materia questione risultato metodo sistema "
        "analisi esame tipo categoria serie schema livello spazio limite "
        "confine contenuto oggetto elemento fattore caratteristica "
        "definizione interpretazione spiegazione disposizione").split()},

    # ── content verbs (mono-ish sense, low metaphor risk) ──
    **{w: "verb" for w in (
        "scrivere insegnare osservare dimostrare aggiungere mostrare "
        "ricevere ottenere conoscere dichiarare stabilire approvare "
        "difendere impedire permettere richiedere riconoscere esistere "
        "accadere pagare imparare aspettare abitare visitare scendere "
        "salire chiudere terminare durare aumentare diminuire dividere "
        "distribuire contare misurare verificare esaminare descrivere "
        "spiegare tradurre pubblicare citare nominare informare discutere "
        "leggere").split()},

    # ── physical / dimensional adjectives ──
    **{w: "adj" for w in (
        "antico breve noto sicuro falso chiaro utile simile diverso "
        "possibile contrario opportuno largo stretto pesante lungo pieno "
        "vuoto esterno interno locale annuale frequente rapido moderno "
        "preciso stabile completo").split()},
}
