"""
Candidate pool for the Italian control-list expansion (~70 → ~300).

Selection rules (same spirit as lemma_dict_controls_it.py, tightened after the robustness checks):

  - concrete / physical / temporal reference, unlikely to carry doctrinal weight
  - NOT on the target list, NOT in the existing control lists (screener enforces)
  - avoid theologically marked words and social-doctrine vocabulary
  - avoid papal-rhetoric metaphor magnets, e.g. roccia (Peter), pastore/gregge/
    agnello/pecora, vigna/vite/frutto/seme, luce/cammino/via/porta-santa uses,
    colomba, serpente, sale, carne, vino/olio/pane (eucharistic), stella/cielo,
    aratro, primavera ("new springtime"), nave/barca (of Peter), chiave (keys)
  - final arbiter is empirical anyway: epoch-coverage screen now, placebo/LOO
    vetting after definitions land. Borderline-but-common words are included
    deliberately (e.g. lampada, mare, oro) — vetting decides, not intuition.

Screen with:  ~/anaconda3/envs/vatpub/bin/python word_lists/screen_control_candidates.py
"""

# lemma -> coarse category (category is bookkeeping only; miner sees
# "control_concrete" for all of them)
CANDIDATES: dict[str, str] = {
    # ── built environment / domestic ──
    "tetto": "built", "scala": "built", "cucina": "built", "stanza": "built",
    "pavimento": "built", "soffitto": "built", "cortile": "built",
    "giardino": "built", "palazzo": "built", "edificio": "built",
    "capanna": "built", "letto": "built", "specchio": "built",
    "lampada": "built", "candela": "built", "orologio": "built",
    "campana": "built", "soglia": "built", "mattone": "built",
    "cancello": "built", "recinto": "built", "magazzino": "built",
    "bottega": "built", "officina": "built", "colonna": "built",
    "torre": "built", "pozzo": "built", "fontana": "built",
    "tegola": "built", "camino": "built", "forno": "built",
    "cantina": "built", "granaio": "built", "stalla": "built",

    # ── nature / geography ──
    "bosco": "nature", "foresta": "nature", "collina": "nature",
    "valle": "nature", "lago": "nature", "mare": "nature",
    "spiaggia": "nature", "riva": "nature", "isola": "nature",
    "prato": "nature", "sasso": "nature", "ghiaccio": "nature",
    "nebbia": "nature", "nuvola": "nature", "tuono": "nature",
    "lampo": "nature", "alba": "nature", "tramonto": "nature",
    "luna": "nature", "erba": "nature", "ramo": "nature",
    "tronco": "nature", "quercia": "nature", "pino": "nature",
    "grotta": "nature", "scoglio": "nature", "sorgente": "nature",
    "ruscello": "nature", "palude": "nature", "pianura": "nature",
    "vetta": "nature", "pendio": "nature", "golfo": "nature",
    "baia": "nature", "duna": "nature", "cascata": "nature",

    # ── animals ──
    "gatto": "animal", "bue": "animal", "asino": "animal",
    "mucca": "animal", "capra": "animal", "maiale": "animal",
    "gallina": "animal", "gallo": "animal", "aquila": "animal",
    "passero": "animal", "corvo": "animal", "tigre": "animal",
    "elefante": "animal", "formica": "animal", "ape": "animal",
    "mosca": "animal", "ragno": "animal", "topo": "animal",
    "coniglio": "animal", "cervo": "animal", "orso": "animal",
    "balena": "animal", "rondine": "animal", "farfalla": "animal",
    "lepre": "animal", "toro": "animal", "vitello": "animal",
    "montone": "animal", "cammello": "animal", "scimmia": "animal",

    # ── food / kitchen (non-eucharistic) ──
    "miele": "food", "riso": "food", "frutta": "food", "mela": "food",
    "pera": "food", "arancia": "food", "limone": "food", "patata": "food",
    "cipolla": "food", "aglio": "food", "pepe": "food", "zucchero": "food",
    "burro": "food", "formaggio": "food", "uovo": "food", "farina": "food",
    "torta": "food", "minestra": "food", "brodo": "food", "aceto": "food",
    "mandorla": "food", "noce": "food", "castagna": "food", "fico": "food",
    "ciliegia": "food", "cavolo": "food", "fagiolo": "food",

    # ── materials / tools ──
    "legno": "material", "ferro": "material", "oro": "material",
    "argento": "material", "rame": "material", "piombo": "material",
    "vetro": "material", "carta": "material", "tessuto": "material",
    "lana": "material", "seta": "material", "cotone": "material",
    "cuoio": "material", "marmo": "material", "gesso": "material",
    "sapone": "material", "corda": "material", "filo": "material",
    "ago": "material", "martello": "material", "sega": "material",
    "ascia": "material", "pala": "material", "zappa": "material",
    "falce": "material", "secchio": "material", "bottiglia": "material",
    "bicchiere": "material", "piatto": "material", "coltello": "material",
    "cucchiaio": "material", "forchetta": "material", "pentola": "material",
    "cera": "material", "paglia": "material", "sughero": "material",
    "stagno": "material", "bronzo": "material", "acciaio": "material",
    "carbone": "material", "cenere": "material", "polvere": "material",
    "fango": "material", "calce": "material", "catrame": "material",

    # ── clothing / personal objects ──
    "vestito": "clothing", "camicia": "clothing", "scarpa": "clothing",
    "cappello": "clothing", "guanto": "clothing", "calza": "clothing",
    "cintura": "clothing", "tasca": "clothing", "bottone": "clothing",
    "anello": "clothing", "collana": "clothing", "tenda": "clothing",
    "borsa": "clothing", "ombrello": "clothing", "fazzoletto": "clothing",
    "cuscino": "clothing", "coperta": "clothing", "lenzuolo": "clothing",
    "pettine": "clothing", "spazzola": "clothing",

    # ── body (non-figurative extensions of the existing set) ──
    "gamba": "body", "ginocchio": "body", "spalla": "body",
    "gomito": "body", "dito": "body", "unghia": "body",
    "capelli": "body", "barba": "body", "naso": "body",
    "orecchio": "body", "dente": "body", "collo": "body",
    "schiena": "body", "stomaco": "body", "polmone": "body",
    "fegato": "body", "osso": "body", "pelle": "body",
    "fronte": "body", "gola": "body", "polso": "body",
    "caviglia": "body", "tallone": "body", "palpebra": "body",

    # ── time / season / measure ──
    "mattina": "time", "mezzogiorno": "time", "settimana": "time",
    "mese": "time", "estate": "time", "inverno": "time",
    "autunno": "time", "stagione": "time", "minuto": "time",
    "ora": "time", "orario": "time", "calendario": "time",
    "metro": "measure", "litro": "measure", "chilometro": "measure",
    "dozzina": "measure", "paio": "measure", "quintale": "measure",
    "tonnellata": "measure", "grammo": "measure",

    # ── transport / urban ──
    "treno": "transport", "carro": "transport", "ruota": "transport",
    "piazza": "transport", "negozio": "transport", "stazione": "transport",
    "galleria": "transport", "ferrovia": "transport",
    "bicicletta": "transport", "motore": "transport", "carrozza": "transport",
    "vagone": "transport", "binario": "transport", "ancora_n": "transport",
    "remo": "transport", "vela": "transport", "timone": "transport",
    "molo": "transport", "faro": "transport",

    # ── everyday verbs (low metaphor risk in curial register) ──
    "dormire": "verb", "mangiare": "verb", "saltare": "verb",
    "scrivere": "verb", "leggere": "verb", "contare": "verb",
    "misurare": "verb", "pesare": "verb", "cucinare": "verb",
    "pulire": "verb", "chiudere": "verb", "scendere": "verb",
    "girare": "verb", "spingere": "verb", "tirare": "verb",
    "tagliare": "verb", "cucire": "verb", "piegare": "verb",
    "bagnare": "verb", "asciugare": "verb", "riempire": "verb",
    "svuotare": "verb", "appendere": "verb", "spegnere": "verb",

    # ── adjectives (colors / dimensions / physical states) ──
    "rosso": "adj", "verde": "adj", "azzurro": "adj", "giallo": "adj",
    "bianco": "adj", "nero": "adj", "grigio": "adj", "largo": "adj",
    "stretto": "adj", "lungo": "adj", "corto": "adj", "rotondo": "adj",
    "quadrato": "adj", "pesante": "adj", "caldo": "adj", "freddo": "adj",
    "umido": "adj", "secco": "adj", "liscio": "adj", "ruvido": "adj",
    "veloce": "adj", "lento": "adj", "spesso_adj": "adj", "sottile": "adj",
    "vuoto": "adj", "pieno": "adj", "bagnato": "adj", "asciutto": "adj",
}

# Words whose dict key differs from the lemma (to dodge Python/name clashes
# or ambiguity): key -> actual lemma
LEMMA_OVERRIDES: dict[str, str] = {
    "ancora_n": "ancora",     # noun "anchor" (homograph of the adverb — needs
                              # POS check at mining; likely dropped in review)
    "spesso_adj": "spesso",   # adjective "thick" (homograph of adverb "often";
                              # same caveat)
}
