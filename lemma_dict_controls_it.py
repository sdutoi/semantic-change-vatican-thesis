"""
Control-word lemma dictionary for the Italian Vatican corpus.

PURPOSE
-------
These ~45 words are *deliberately not expected* to undergo doctrinal
semantic change across 1800–2024. They serve as a **null baseline** for
the co-shift pipeline:

    * SAMD significance rate on controls → empirical false-positive floor
    * SVA distribution on controls → direction-aware permutation null
    * Any target word whose SVA does NOT exceed the control 95th
      percentile should be downgraded from "systemic" to "stable".

SELECTION CRITERIA
------------------
- Concrete, physical, or temporal reference (unlikely to gain doctrinal weight)
- Present in Italian across the whole corpus span (not neologisms / archaisms)
- Lemmas that spaCy's it_core_news_sm handles cleanly
- Explicitly avoided: anything on the target list, anything theologically
  marked (e.g. cuore, anima, spirito, chiesa), anything from the social-
  doctrine field (popolo, lavoro, famiglia — those are targets).
"""

LEMMA_DICT: dict[str, str] = {
    # ── Concrete nouns — built environment / domestic ──
    "porta":       "porta",
    "finestra":    "finestra",
    "tavolo":      "tavolo",
    "sedia":       "sedia",
    "muro":        "muro",
    "strada":      "strada",
    "ponte":       "ponte",

    # ── Concrete nouns — natural world ──
    "albero":      "albero",
    "fiume":       "fiume",
    "montagna":    "montagna",
    "pietra":      "pietra",
    "sabbia":      "sabbia",
    "foglia":      "foglia",
    "pioggia":     "pioggia",
    "vento":       "vento",
    "neve":        "neve",

    # ── Concrete nouns — food / material ──
    "pane":        "pane",
    "acqua":       "acqua",
    "latte":       "latte",

    # ── Concrete nouns — animals ──
    "cavallo":     "cavallo",
    "uccello":     "uccello",
    "cane":        "cane",

    # ── Body / physical (avoiding cuore, anima, sangue) ──
    "mano":        "mano",
    "piede":       "piede",
    "occhio":      "occhio",
    "braccio":     "braccio",
    "bocca":       "bocca",

    # ── Temporal / quantitative ──
    "giorno":      "giorno",
    "mese":        "mese",
    "settimana":   "settimana",
    "notte":       "notte",
    "mattina":     "mattina",
    "sera":        "sera",
    "numero":      "numero",

    # ── Generic spatial / abstract-but-neutral ──
    "modo":        "modo",
    "caso":        "caso",
    "volta":       "volta",
    "luogo":       "luogo",
    "parte":       "parte",
    "lato":        "lato",
    "inizio":      "inizio",

    # ── Plain nominals ──
    "libro":       "libro",
    "nome":        "nome",
    "voce":        "voce",
    "colore":      "colore",

    # ════════════════════════════════════════════════════════
    # Expansion of the list (corpus-frequency-screened, curated; see
    # word_lists/control_expansion_final_it.csv for provenance).
    # Pending empirical vetting via stress_placebo_controls.py.
    # ════════════════════════════════════════════════════════

    # ── abstract ──
    "analisi":       "analisi",
    "argomento":     "argomento",
    "arte":          "arte",
    "beneficio":     "beneficio",
    "caratteristica": "caratteristica",
    "categoria":     "categoria",
    "circostanza":   "circostanza",
    "confine":       "confine",
    "contenuto":     "contenuto",
    "danno":         "danno",
    "decreto":       "decreto",
    "definizione":   "definizione",
    "difficoltà":    "difficoltà",
    "disposizione":  "disposizione",
    "dubbio":        "dubbio",
    "effetto":       "effetto",
    "elemento":      "elemento",
    "errore":        "errore",
    "esame":         "esame",
    "fattore":       "fattore",
    "forma":         "forma",
    "giudizio":      "giudizio",
    "grado":         "grado",
    "interpretazione": "interpretazione",
    "limite":        "limite",
    "livello":       "livello",
    "materia":       "materia",
    "memoria":       "memoria",
    "metodo":        "metodo",
    "motivo":        "motivo",
    "norma":         "norma",
    "occasione":     "occasione",
    "oggetto":       "oggetto",
    "opinione":      "opinione",
    "origine":       "origine",
    "pensiero":      "pensiero",
    "pericolo":      "pericolo",
    "prova":         "prova",
    "punto":         "punto",
    "questione":     "questione",
    "risultato":     "risultato",
    "schema":        "schema",
    "serie":         "serie",
    "sistema":       "sistema",
    "somma":         "somma",
    "spazio":        "spazio",
    "spiegazione":   "spiegazione",
    "studio":        "studio",
    "tipo":          "tipo",
    "uso":           "uso",
    "vantaggio":     "vantaggio",
    "vicenda":       "vicenda",

    # ── adj ──
    "annuale":       "annuale",
    "antico":        "antico",
    "breve":         "breve",
    "chiaro":        "chiaro",
    "completo":      "completo",
    "contrario":     "contrario",
    "diverso":       "diverso",
    "esterno":       "esterno",
    "falso":         "falso",
    "frequente":     "frequente",
    "interno":       "interno",
    "largo":         "largo",
    "locale":        "locale",
    "lungo":         "lungo",
    "moderno":       "moderno",
    "noto":          "noto",
    "opportuno":     "opportuno",
    "pesante":       "pesante",
    "pieno":         "pieno",
    "possibile":     "possibile",
    "preciso":       "preciso",
    "rapido":        "rapido",
    "sicuro":        "sicuro",
    "simile":        "simile",
    "stabile":       "stabile",
    "stretto":       "stretto",
    "utile":         "utile",
    "vuoto":         "vuoto",

    # ── calendar ──
    "agosto":        "agosto",
    "aprile":        "aprile",
    "dicembre":      "dicembre",
    "domenica":      "domenica",
    "febbraio":      "febbraio",
    "gennaio":       "gennaio",
    "giovedì":       "giovedì",
    "giugno":        "giugno",
    "luglio":        "luglio",
    "lunedì":        "lunedì",
    "maggio":        "maggio",
    "martedì":       "martedì",
    "marzo":         "marzo",
    "mercoledì":     "mercoledì",
    "novembre":      "novembre",
    "ottobre":       "ottobre",
    "sabato":        "sabato",
    "settembre":     "settembre",
    "venerdì":       "venerdì",

    # ── concrete_adj ──
    "spesso":        "spesso",

    # ── concrete_body ──
    "fronte":        "fronte",

    # ── concrete_built ──
    "letto":         "letto",
    "palazzo":       "palazzo",
    "specchio":      "specchio",

    # ── concrete_clothing ──
    "tenda":         "tenda",

    # ── concrete_food ──
    "frutta":        "frutta",

    # ── concrete_material ──
    "cenere":        "cenere",
    "filo":          "filo",
    "seta":          "seta",

    # ── concrete_nature ──
    "bosco":         "bosco",
    "isola":         "isola",
    "mare":          "mare",
    "sorgente":      "sorgente",

    # ── concrete_time ──
    "ora":           "ora",

    # ── concrete_transport ──
    "ancora":        "ancora",

    # ── concrete_verb ──
    "spingere":      "spingere",

    # ── everyday ──
    "altezza":       "altezza",
    "arma":          "arma",
    "cena":          "cena",
    "cibo":          "cibo",
    "debito":        "debito",
    "fame":          "fame",
    "gioco":         "gioco",
    "lacrima":       "lacrima",
    "malattia":      "malattia",
    "onda":          "onda",
    "peso":          "peso",
    "premio":        "premio",
    "rete":          "rete",
    "riposo":        "riposo",
    "sogno":         "sogno",
    "testa":         "testa",
    "viaggio":       "viaggio",

    # ── geo ──
    "africa":        "africa",
    "america":       "america",
    "europa":        "europa",
    "italia":        "italia",
    "milano":        "milano",
    "oriente":       "oriente",
    "roma":          "roma",

    # ── institution ──
    "diocesi":       "diocesi",
    "federazione":   "federazione",
    "regione":       "regione",
    "repubblica":    "repubblica",

    # ── number ──
    "cinque":        "cinque",
    "dieci":         "dieci",
    "mille":         "mille",
    "quarto":        "quarto",
    "terzo":         "terzo",

    # ── place ──
    "aula":          "aula",
    "basilica":      "basilica",
    "cappella":      "cappella",
    "cattedra":      "cattedra",
    "cattedrale":    "cattedrale",
    "continente":    "continente",
    "ingresso":      "ingresso",
    "monte":         "monte",
    "ospedale":      "ospedale",
    "piazza":        "piazza",
    "quartiere":     "quartiere",
    "sala":          "sala",
    "santuario":     "santuario",
    "territorio":    "territorio",
    "tomba":         "tomba",
    "tribunale":     "tribunale",
    "università":    "università",
    "zona":          "zona",

    # ── role ──
    "abitante":      "abitante",
    "adulto":        "adulto",
    "alunno":        "alunno",
    "anziano":       "anziano",
    "arcivescovo":   "arcivescovo",
    "artista":       "artista",
    "autore":        "autore",
    "bambino":       "bambino",
    "cardinale":     "cardinale",
    "collega":       "collega",
    "direttore":     "direttore",
    "docente":       "docente",
    "dottore":       "dottore",
    "francese":      "francese",
    "genitore":      "genitore",
    "giudice":       "giudice",
    "insegnante":    "insegnante",
    "maestro":       "maestro",
    "medico":        "medico",
    "ospite":        "ospite",
    "parroco":       "parroco",
    "presidente":    "presidente",
    "prete":         "prete",
    "ragazzo":       "ragazzo",
    "segretario":    "segretario",
    "studente":      "studente",
    "tedesco":       "tedesco",
    "vescovo":       "vescovo",

    # ── text ──
    "capitolo":      "capitolo",
    "codice":        "codice",
    "commento":      "commento",
    "documento":     "documento",
    "formula":       "formula",
    "frase":         "frase",
    "giornale":      "giornale",
    "lettera":       "lettera",
    "lettura":       "lettura",
    "musica":        "musica",
    "pagina":        "pagina",
    "poesia":        "poesia",
    "pubblicazione": "pubblicazione",
    "radio":         "radio",
    "stampa":        "stampa",
    "televisione":   "televisione",
    "testo":         "testo",

    # ── time ──
    "data":          "data",
    "epoca":         "epoca",
    "età":           "età",
    "fase":          "fase",
    "periodo":       "periodo",
    "ritmo":         "ritmo",
    "secolo":        "secolo",
    "stagione":      "stagione",
    "tappa":         "tappa",

    # ── verb ──
    "abitare":       "abitare",
    "accadere":      "accadere",
    "aggiungere":    "aggiungere",
    "approvare":     "approvare",
    "aspettare":     "aspettare",
    "aumentare":     "aumentare",
    "chiudere":      "chiudere",
    "citare":        "citare",
    "conoscere":     "conoscere",
    "contare":       "contare",
    "descrivere":    "descrivere",
    "dichiarare":    "dichiarare",
    "difendere":     "difendere",
    "diminuire":     "diminuire",
    "dimostrare":    "dimostrare",
    "discutere":     "discutere",
    "distribuire":   "distribuire",
    "dividere":      "dividere",
    "durare":        "durare",
    "esaminare":     "esaminare",
    "esistere":      "esistere",
    "imparare":      "imparare",
    "impedire":      "impedire",
    "informare":     "informare",
    "insegnare":     "insegnare",
    "leggere":       "leggere",
    "misurare":      "misurare",
    "mostrare":      "mostrare",
    "nominare":      "nominare",
    "osservare":     "osservare",
    "ottenere":      "ottenere",
    "pagare":        "pagare",
    "permettere":    "permettere",
    "pubblicare":    "pubblicare",
    "ricevere":      "ricevere",
    "richiedere":    "richiedere",
    "riconoscere":   "riconoscere",
    "salire":        "salire",
    "scendere":      "scendere",
    "scrivere":      "scrivere",
    "spiegare":      "spiegare",
    "stabilire":     "stabilire",
    "terminare":     "terminare",
    "tradurre":      "tradurre",
    "verificare":    "verificare",
    "visitare":      "visitare",

}

CONTROL_WORDS = list(LEMMA_DICT.keys())

# Alias so the binary/co-shift scripts can do
#   from lemma_dict_controls_it import LEMMA_DICT, TARGET_WORDS
# in place of the target-set import without further code changes.
TARGET_WORDS = CONTROL_WORDS
