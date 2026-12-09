"""
Theological-invariant control lemma dictionary (Italian Vatican corpus).

PURPOSE
-------
A second negative-control class that is
*closer in register* to the targets than the concrete-noun controls in
`lemma_dict_controls_it.py`. These words are central to Catholic dogma
and the lexicon of the Mass / catechesis. Their referents (God, Christ,
Mary, the sacraments, scriptural figures, eschatology) are stipulated
by doctrine and have not undergone the kind of doctrinal re-framing
that the social-magisterium target list is designed to catch.

WHY A SECOND CONTROL CLASS
--------------------------
The concrete controls (muro, pioggia, anno, …) calibrate the
*corpus-wide style drift* of everyday Italian. The theological
controls calibrate drift *inside the religious register itself*:

    * concrete-control noise floor    → corpus-wide register drift
    * theological-control noise floor → register drift restricted to
                                        the theological lexicon

If the two floors agree (within sampling noise), the artefact is
register-wide. If the theological floor is **lower**, the original
calibration was conservative — the LLM's stylistic fingerprint moves
the everyday vocabulary more than the doctrinal vocabulary.

PRUNING RULE
------------
A control word is admitted only if its **referent is dogmatically
fixed across 1800–2024** *and* its corpus contexts are not dominated
by an idiom or polysemy that would conflate distinct senses. Words
with a documented post–Vatican II re-framing of emphasis are excluded
even when their dogmatic core is stable, because the corpus contexts
will reflect the re-framing.

Words considered and *dropped* under this rule (with rationale):

    comunione   — shifted from "sacrament" to "ecclesial communion
                  / communio" post-Vatican II.
    grazia      — pre-/post-Vatican II grace theology (de Lubac,
                  Rahner, Gaudium et Spes) is itself a doctrinal
                  re-framing.
    peccato     — "structural sin / social sin" under JPII is a
                  textbook re-framing case.
    salvezza    — broadened post-Vatican II (Lumen Gentium, Nostra
                  Aetate, universalist tendencies).
    anima       — body–soul dualism softened toward integral
                  anthropology; possibly drifted.
    madonna     — redundant with `maria`; tends devotional/colloquial
                  rather than dogmatic.
    santo       — high polysemy (adjective + noun + idioms:
                  Spirito Santo, Padre Santo, Santo Padre, anno
                  santo); contexts conflate distinct senses.
    miracolo    — register shifted from credulous-narrative to
                  cautious-theological.
    purgatorio  — frequency drops sharply post-Vatican II; sparse
                  late-era data → noisy estimate rather than flat
                  signal.

Result: 27 retained controls.

CAVEAT
------
A small number of retained words may still show real shifts of
emphasis (e.g.\ `eucaristia, vangelo` under Vatican II liturgical
reform). That is acceptable: we are estimating a distribution, not
requiring unanimity. Any survivors become qualitative discussion
points, not failure cases.

SELECTION CRITERIA (RETAINED)
-----------------------------
- Central to Catholic dogma or sacramental life (and therefore present
  across 1800–2024 with substantially the same referent).
- Lemma stable across the corpus span (no archaic spellings).
- spaCy `it_core_news_sm` lemmatises cleanly; lowercased lookup works.
- Distinct from the target list (`lemma_dict_it.py`) — in particular
  *carità, pietà, cupidigia, valore, giustizia, morale, male, bene,
  legge, creatore, umana* are targets and are excluded here.
- Avoid nouns whose family / civil sense competes with the theological
  one (e.g.\ `padre, figlio`).
- Survives the pruning rule above.
"""

LEMMA_DICT: dict[str, str] = {
    # ── Persons of the Trinity / Marian / scriptural figures ──
    "dio":          "dio",
    "gesù":         "gesù",
    "cristo":       "cristo",
    "maria":        "maria",
    "vergine":      "vergine",
    "spirito":      "spirito",
    "trinità":      "trinità",

    # ── Hierarchy of holiness / scriptural roles ──
    "apostolo":     "apostolo",
    "evangelista":  "evangelista",
    "profeta":      "profeta",
    "angelo":       "angelo",
    "martire":      "martire",

    # ── Sacraments and liturgy ──
    "battesimo":    "battesimo",
    "eucaristia":   "eucaristia",
    "sacramento":   "sacramento",
    "messa":        "messa",
    "liturgia":     "liturgia",

    # ── Scripture / cross ──
    "vangelo":      "vangelo",
    "scrittura":    "scrittura",
    "croce":        "croce",
    "crocifisso":   "crocifisso",

    # ── Eschatology and theological abstracta ──
    "paradiso":     "paradiso",
    "inferno":      "inferno",
    "redenzione":   "redenzione",
    "resurrezione": "resurrezione",
    "preghiera":    "preghiera",
    "eternità":     "eternità",
}

CONTROL_WORDS = list(LEMMA_DICT.keys())

# Alias so phase scripts can do
#   from lemma_dict_controls_theo_it import LEMMA_DICT, TARGET_WORDS
# in place of the target-set import without further code changes.
TARGET_WORDS = CONTROL_WORDS
