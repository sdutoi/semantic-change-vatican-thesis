"""
Manual lemma overrides for the 135 Italian target words.

Maps surface form (as it appears in the target list / rankings)
to the lemma that spaCy's it_core_news_sm would produce.
Identity mappings are included for completeness — they cost nothing
and make the dict self-documenting.

Usage:
    from lemma_dict_it import LEMMA_DICT
    search_lemma = LEMMA_DICT[surface_form]
"""

LEMMA_DICT: dict[str, str] = {
    # ── Expected high-shift movers ─────────────────────────
    "dipendere":      "dipendere",
    "mercato":        "mercato",
    "concorrenza":    "concorrenza",
    "remunerazione":  "remunerazione",
    "economia":       "economia",
    "abuso":          "abuso",
    "promozione":     "promozione",
    "accordare":      "accordare",
    "indifferenza":   "indifferenza",
    "stipendio":      "stipendio",
    "occupazione":    "occupazione",
    "opprimere":      "opprimere",
    "dipendenza":     "dipendenza",
    "paga":           "paga",
    "alleviare":      "alleviare",
    "castità":        "castità",
    "ingiustizia":    "ingiustizia",
    "novità":         "novità",
    "efficienza":     "efficienza",
    "disagio":        "disagio",
    "usura":          "usura",

    # ── Plurals → singular lemma ───────────────────────────
    "lavoratori":     "lavoratore",
    "operai":         "operaio",
    "classi":         "classe",
    "altissimi":      "altissimo",
    "alti":           "alto",
    "fratelli":       "fratello",
    "proletari":      "proletario",
    "piaceri":        "piacere",
    "servi":          "servo",
    "terreni":        "terreno",
    "beni":           "bene",
    "molti":          "molto",
    "pochi":          "poco",
    "leggi":          "legge",
    "mali":           "male",
    "poveri":         "povero",

    # ── Feminine / inflected adjectives ────────────────────
    "pubblica":       "pubblico",
    "umana":          "umano",
    "insaziabile":    "insaziabile",
    "sfrenata":       "sfrenato",
    "dura":           "duro",
    "sociale":        "sociale",
    "servile":        "servile",

    # ── Reflexive / pronominal verbs ───────────────────────
    "sottomettersi":  "sottomettere",
    "rivendicare":    "rivendicare",
    "accrescere":     "accrescere",
    "ridurre":        "ridurre",
    "migliorare":     "migliorare",
    "mantenere":      "mantenere",
    "mancare":        "mancare",
    "lenire":         "lenire",

    # NOTE: "bene comune" (common good) and "diritti umani" (human rights)
    # were dropped from it.txt on 2026-07-28 — multi-word phrases can never
    # mine under phase1's single-token _extract_windows() matcher (see
    # docs/investigated_results.md, Finding 1). Do NOT re-add either as a
    # LEMMA_DICT key: TARGET_WORDS is derived from this dict's keys, not
    # from it.txt directly, so a stale multi-word key here would silently
    # keep wasting mining cycles even after being removed from the list.

    # ── Identity mappings (surface = lemma) ────────────────
    "marito":         "marito",
    "popolazione":    "popolazione",
    "autorità":       "autorità",
    "dignità":        "dignità",
    "industria":      "industria",
    "accesso":        "accesso",
    "sviluppo":       "sviluppo",
    "distanza":       "distanza",
    "lusso":          "lusso",
    "inerzia":        "inerzia",
    "sesso":          "sesso",
    "salario":        "salario",
    "amministratore": "amministratore",
    "socialismo":     "socialismo",
    "fortuna":        "fortuna",
    "colpevole":      "colpevole",
    "equità":         "equità",
    "silenzio":       "silenzio",
    "debole":         "debole",
    "guadagno":       "guadagno",
    "contributo":     "contributo",
    "donna":          "donna",
    "guerra":         "guerra",
    "benessere":      "benessere",
    "ruolo":          "ruolo",
    "persona":        "persona",
    "assistenza":     "assistenza",
    "costo":          "costo",
    "oppressione":    "oppressione",
    "responsabilità": "responsabilità",
    "scienza":        "scienza",
    "necessità":      "necessità",
    "ingiusto":       "ingiusto",
    "male":           "male",
    "povertà":        "povertà",
    "povero":         "povero",
    "legislatore":    "legislatore",
    "forte":          "forte",
    "ricco":          "ricco",
    "governo":        "governo",
    "mezzi":          "mezzo",
    "abbondanza":     "abbondanza",
    "progresso":      "progresso",
    "moglie":         "moglie",
    "terra":          "terra",
    "libertà":        "libertà",
    "denaro":         "denaro",
    "sangue":         "sangue",
    "arbitrio":       "arbitrio",
    "uomo":           "uomo",
    "estremo":        "estremo",
    "miseria":        "miseria",
    "politica":       "politica",
    "bene":           "bene",
    "bisogno":        "bisogno",
    "differenza":     "differenza",
    "creatore":       "creatore",
    "moltitudine":    "moltitudine",
    "valore":         "valore",
    "padrone":        "padrone",
    "diritto":        "diritto",
    "impegno":        "impegno",
    "lavoro":         "lavoro",
    "legge":          "legge",
    "dolore":         "dolore",
    "famiglia":       "famiglia",
    "condizione":     "condizione",
    "necessario":     "necessario",
    "professione":    "professione",
    "giogo":          "giogo",
    "ricchezza":      "ricchezza",
    "proprietà":      "proprietà",
    "giustizia":      "giustizia",
    "pace":           "pace",
    "fatica":         "fatica",
    "crudele":        "crudele",
    "carità":         "carità",
    "morale":         "morale",
    "capitale":       "capitale",
    "pietà":          "pietà",
    "cupidigia":      "cupidigia",

    # ── Synced from VatPub/target_lists/it.txt (2026-07-28) ────
    # This dict used to be a static 134-word snapshot that had drifted out
    # of sync with it.txt (192 words) — 58 words in the target list were
    # silently never fed to phase1 at all (not a mining-gate failure, they
    # simply weren't in TARGET_WORDS). See docs/investigated_results.md,
    # "Finding: 58 orphaned IT target words". This block brings the dict
    # back in sync. Two entries need a real override (plural -> singular,
    # same pattern as "lavoratori"->"lavoratore" above); everything else
    # is already in its base singular/masculine form (identity mapping).
    "compensi":       "compenso",    # was matching 0 rows as its own lemma;
                                      # "compensi" is the plural of "compenso"
    "sorelle":        "sorella",     # plural -> singular, mirrors "fratelli"->"fratello"

    "aborto":         "aborto",
    "accelerazione":  "accelerazione",
    "aggregazione":   "aggregazione",
    "agiatezza":      "agiatezza",
    "agiato":         "agiato",
    "angustia":       "angustia",
    "aristocrazia":   "aristocrazia",
    "armamento":      "armamento",
    "concentrazione": "concentrazione",
    "democrazia":     "democrazia",
    "depositario":    "depositario",
    "dignitoso":      "dignitoso",
    "disoccupazione": "disoccupazione",
    "disparità":      "disparità",
    "disuguaglianza": "disuguaglianza",
    "disumano":       "disumano",
    "dominatore":     "dominatore",
    "esagerato":      "esagerato",
    "fabbrica":       "fabbrica",
    "imperialismo":   "imperialismo",
    "imprenditore":   "imprenditore",
    "indigente":      "indigente",
    "ineguaglianze":  "ineguaglianze",
    "ingordo":        "ingordo",
    "internazionale": "internazionale",
    "liberismo":      "liberismo",
    "macchina":       "macchina",
    "malessere":      "malessere",
    "monarchia":      "monarchia",
    "offensivo":      "offensivo",
    "omosessualità":  "omosessualità",
    "opzione":        "opzione",
    "organismo":      "organismo",
    "paradiso":       "paradiso",
    "piaga":          "piaga",
    "prepotenza":     "prepotenza",
    "prepotere":      "prepotere",
    "produzione":     "produzione",
    "proporzionale":  "proporzionale",
    "rapporto":       "rapporto",
    "ridondanza":     "ridondanza",
    "ripartizione":   "ripartizione",
    "risparmio":      "risparmio",
    "rivendicazione": "rivendicazione",
    "scienziato":     "scienziato",
    "sete":           "sete",
    "sindacato":      "sindacato",
    "solidarietà":    "solidarietà",
    "speculatore":    "speculatore",
    "strettezza":     "strettezza",
    "stridente":      "stridente",
    "struttura":      "struttura",
    "sussidiarietà":  "sussidiarietà",
    "liberalismo":    "liberalismo",   # was TARGET_ABSENT — see investigated_results.md item 1
    "omosessuale":    "omosessuale",   # adjective form, added alongside "omosessualità"
                                        # (noun) to recover the homosexuality concept — item 4
}

# Convenience list of all surface forms
TARGET_WORDS = list(LEMMA_DICT.keys())
