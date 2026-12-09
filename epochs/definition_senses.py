"""
epochs / Keyword sense counts for the supported words of the K = 50 run.
=======================================================================

For every supported flag on the four calendar transitions (and the Leo XIV
flag on `macchina`), count the generated definitions in the two cells by
sense.  A sense is a keyword pattern written after reading the cells.  The
cells were read, and the senses and patterns written, by a language model
(Claude Fable 5.2, as a coding assistant), and checked afterwards by the
author.  The patterns are below, so every count in chapters 6 and 7 can be
recomputed.

A definition goes to the sense whose pattern matches earliest in the string
(the head of a definition carries the sense; "X, not Y" then counts as X).
Words marked PRIORITY use the listed order instead.  A definition that
matches no pattern is counted as "other".

This is a reading aid, not a test.  The counts are keyword counts, not a
manual annotation, and a cell is a diversity sample, not a sense share.

Usage:
    python epochs/definition_senses.py              # write the CSV, print the counts
    python epochs/definition_senses.py --other      # also list the unmatched definitions
    python epochs/definition_senses.py --show usura # list one word with its assigned sense

Writes epochs_v2/k50/definition_sense_counts.csv
"""

import os
import re
import sys

import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
K50 = os.path.join(ROOT, "epochs_v2", "k50")
OUT = os.path.join(K50, "definition_sense_counts.csv")
POPES = os.path.join(ROOT, "epochs_v2", "popes")
OUT_POPES = os.path.join(POPES, "definition_sense_counts.csv")

EPOCHS = ["1800_1890", "1891_1958", "1959_1978", "1979_2012", "2013_2024", "2025_2026"]
NEXT = dict(zip(EPOCHS[:-1], EPOCHS[1:]))
MAIN_TR = EPOCHS[:4]

# word -> English gloss of the lemma (for the table)
GLOSS = {
    "abuso": "abuse", "accesso": "access", "altissimi": "most high", "amministratore": "administrator",
    "autorità": "authority", "capitale": "capital", "classi": "classes", "concorrenza": "competition",
    "dignità": "dignity", "dipendenza": "dependence", "diritto": "right, law", "distanza": "distance",
    "economia": "economy", "efficienza": "efficiency", "fortuna": "fortune", "fratelli": "brothers",
    "governo": "government", "legge": "law", "macchina": "machine", "occupazione": "occupation",
    "operai": "workers", "padrone": "master", "povertà": "poverty", "professione": "profession",
    "responsabilità": "responsibility", "servile": "servile", "silenzio": "silence", "sorelle": "sisters",
    "usura": "usury",
    "denaro": "money", "dipendere": "to depend", "fabbrica": "factory, fabric", "moglie": "wife", "poveri": "the poor",
    "proprietà": "property", "sussidiarietà": "subsidiarity", "terra": "earth, land",
}

# word -> ordered list of (sense label, pattern).  Patterns are matched on the lower-cased definition.
SENSES = {
    "abuso": [
        ("harm done to a person", r"sessual|violenz|maltrattament|minor|bambin|vittim|molestia|abusi (nella|di ogni)|lesivo|sopruso|oppressione"),
        ("misuse of a thing", r"\buso\b|eccesso|sfruttamento (ecologic|irresponsabile)|cattiva gestione|dipendenza da|violazione della disciplina|deviazioni|comportamento scorretto"),
    ],
    "accesso": [
        ("to God or the sacraments", r"\bdio\b|padre|cristo|spirito santo|regno dei cieli|misericordia|sacrament|eucarist|sacerdozio|scrittura|mistero|vergine|maria|perdono|celesti|anime|rivelata|beni spirituali|\bluce\b|nuova umanità"),
        ("to goods, services or work", r"usufruire|ottenere|ottenimento|disporre|utilizzare|\bbeni\b|medicinal|\bcure\b|sanitari|pension|alloggio|cultura|istruzione|sapere|studi\b|educazione|lavoro|mercati|\bterra\b|nutrimento|informazion|livello di vita|condizione umana|diritti"),
        ("entry or admission", r"ingresso|entrare|ammissione|partecip|consult|raggiung|avvicin|arrivo"),
    ],
    "altissimi": [
        ("the Most High, God", r"\bdio\b|altissimo|onnipotente"),
        ("very high, adjective", r"elevat|suprem|sublim|eccels|somm[ie]|nobil|importanza|grandissim|massim|altissim[ao] (livello|onore)|dignità|livelli"),
    ],
    "amministratore": [
        ("of a diocese", r"dioces|vicari|sede (episcopale|vacante)|apostolic|responsabile ecclesiastico|giurisdizione ecclesiastica"),
        ("steward of God's gifts", r"misteri|ministeri di dio|da dio|beni spirituali|chiese di cristo"),
        ("of goods or public affairs", r"gest|pubblic|govern|comuni|dirigente|direzione|stato|regge"),
    ],
    "autorità": [
        ("office-holders", r"rappresentant|persone (che|con)|responsabili|istituzioni|dirigenti|funzionari|cariche|\bent[ei]\b|organi |istanz|pastori e maestri|chi esercita"),
        ("power", r"potere|potestà|diritto|prestigio|governo|servizio|responsabilità di|esercizio"),
    ],
    "capitale": [
        ("capital city", r"città|sede del (governo|potere)|centro"),
        ("capital punishment", r"morte"),
        ("fundamental, adjective", r"fondamental|importanza|^principale"),
        ("wealth, means of production", r"ricchezz|risorse|mezzi|finanziar|proprietari|\bbeni\b|patrimonio"),
    ],
    "classi": [
        ("procurement categories", r"merceologic|specializzazione|operatori economici|beni, servizi|beni e servizi"),
        ("school classes", r"student|alunn|scolastic|\baule\b|compagni di classe|catechesi|leva"),
        ("the port of Ravenna (Classe)", r"porto (romano )?di ravenna|antico porto"),
        ("ranks of believers or persons", r"categorie di (cristiani|credenti|membri|persone considerate)|di merito|classe media della santità"),
        ("social classes", r"social|ceti|dirigent|strati|categorie (di persone|della)|società|gruppi o categorie della"),
    ],
    "concorrenza": [
        ("in public contracts", r"contratti pubblici|aggiudicazion|appalt|operatori economici|offerent|gare pubbliche|fornitori|affidament"),
        ("in the market", r"econom|mercat|impres|commerc|merci|produ|multinazional|editric|pesca|importazion|emittenza|armamenti"),
        ("rivalry", r"rivalit|competizion|contrast|\bgara\b|invidia|contrapposizione|competere|opposizione|paura"),
    ],
    "dignità": [
        ("rank or office", r"rango|carica|incarico|ufficio|cardinali|episcopale|sacerdot|prestigio|solennità|onorific|gerarchia|missione così alta"),
        ("worth of the human person", r"intrinsec|persona|uomo|essere umano|umana|donna|inviolabil|intangibil"),
        ("worth of a calling or state", r"valore|nobil|decoro|grandezza|condizione|splendore|qualità|rispetto"),
    ],
    "dipendenza": [
        ("under church authority", r"vescov|\bpapa\b|pontefice|gerarch|segreteria|congregazione|collegio|ordinari|magistero|vicario|istituto|\bent[ei]\b|superiori|maestro delle|pastore supremo|don bosco|autorità ecclesiastica"),
        ("addiction", r"assuefazione|droga|alcol|attaccamento"),
        ("interdependence", r"interdipenden|interconness|reciproc"),
        ("economic or political", r"econom|politic|paesi|nazioni|genitori|datore|lavorativa|sfruttamento"),
        ("on God", r"\bdio\b|cristo|spirito|divin|grazia|creat|provvidenza|verità|signore|principio|bene assoluto"),
        ("subordination, other", r"subordina|sottomissione|soggezione|soggett|autorità|obbedienza|bisogno|affidarsi"),
    ],
    "diritto": [
        ("law, a body of norms", r"norm|canonic|ordinamento|diritto romano|disciplina giuridica|\bla legge\b|^legge"),
        ("a right, what is due", r"spetta|facoltà|prerogativa|diritti|pretesa|libertà|dovuto|rivendicazione|titolo|tutela|garanzia|riconoscimento|potere legittimo|autorità e competenza|diritto umano|potestà"),
        ("upright, adjective", r"rett[oa]\b|giusto e conforme"),
    ],
    "distanza": [
        ("interval of time", r"intervallo|tempo trascorso|periodo di tempo|temporale|anni trascorsi|numero di anni"),
        ("remote, not in person", r"da remoto|non in presenza|senza (necessità di )?presenza|online|virtual|digital|partecipare da casa"),
        ("physical or geographic", r"geografic|lontananza fisica|spazi|kilometro|isole|parrocchie|fisicamente|lontananza (delle|fra i gruppi)|grandi distanze"),
        ("separation of persons, or from God", r"separa|lontan|divario|differenza|allontanamento|scarto|distacco|vicinanza|estraneità"),
    ],
    "economia": [
        ("Holy See finances", r"santa sede|vatican|dicaster|segreteria|ufficio amministrativo|organismi e uffici"),
        ("economy of salvation", r"salv|grazia|divin|provvid|sacrament|redenzione|mediazione|santità|rivelazione|misericordia|sacrificio|vita cristiana"),
        ("household, thrift, economy of means", r"\bcasa\b(?! comune)|domestic|risparmio|parsimon|proprio patrimonio|semplic|poco spazio"),
        ("economic system", r"produ|econom|risorse|ricchezz|finanz|mercato|lavoro|\bbeni\b|sistema|attività|gestione|amministrazione|sviluppo|profitto|organizzazione|nazione|ordinamento"),
    ],
    "efficienza": [
        ("of the Church's work", r"chiesa|pastoral|mission|evangel|cristian|carità|spiritual|religios|dioces|sacerdot|apostol|associativa"),
        ("economic or productive", r"econom|produtt|rendimento|risorse|azienda|lavor|minimo|redditiz|rapid|benessere materiale"),
        ("working well, general", r"funzion|capacità|efficac|vigore|buon"),
    ],
    "fortuna": [
        ("makeshift", r"di fortuna|precari|provvisori|improvvisat"),
        ("wealth, prosperity", r"ricchezz|patrimoni|\bbeni\b|prosperità|benessere|risparmio|condizione economica|redditi|denaro|migliori condizioni"),
        ("lot, chance", r"sorte|\bcaso\b|casual|destino|successo|esito"),
        ("privilege, grace", r"privilegio|grazia|gioia|possibilità|dono|opportunità|occasione|felic|beatitudine|bene\b|beneficio|circostanza favorevole|favorevole condizione|momento favorevole|sollievo|benevolenza|condizione favorevole|certezza|scoperta|vantaggio"),
    ],
    "fratelli": [
        ("separated Christians", r"separat|altre confessioni"),
        ("bishops and clergy addressed", r"vescov|clero|cardinal|episcopat|ordinari|patriarchi|sacerdot|confratelli"),
        ("all people, the needy", r"uomini|esseri umani|bisognos|poveri|prossimo|società umana|gli uni gli altri|solidarietà"),
        ("fellow believers", r"fedeli|comunità|credenti|cristiani|chiesa|fede|compagni"),
    ],
    "governo": [
        ("of the Church", r"chiesa|pastoral|diocesi|ecclesial|congregazione|comunità religiosa|gregge|presbiteri|cristo"),
        ("of a state, state authorities", r"stat[oi]|statal|politic|autorità|pubblic|ministr|paese|esecutivo|popoli|governi|repubblica|nazione"),
    ],
    "legge": [
        ("Jewish law, its teachers", r"mos[èe]|mosaic|ebraic|giudaic|dottori|scribi|farisei|rabbinic|israele|giacobbe|lapidazione|circoncisione|prescrizion[ei] religios|norm[ae] religios"),
        ("civil or canon law", r"giuridic|canonic|stat[oi]|civile|normativ|ordinamento|magistrat|giudice|nazioni|cittadini|contabilità|istituzioni|norma suprema della chiesa|norma comune"),
        ("law of God, moral or natural law", r"\bdio\b|divin|moral|natural|amore|comandament|vangel|evangel|signore|carità|precett|padre|cuore|creato"),
    ],
    "macchina": [
        ("car", r"automobil|\bauto\b"),
        ("artificial intelligence, computing", r"intelligenza artificiale|un’intelligenza|intelligente|\bia\b|computer|robot|calcol|computazionale|artificial|cognitiv|automatizzat|elettronic"),
        ("organisation or system", r"apparato|organizzazione|sistema|struttura organizzativa|burocrate|poteri pubblici"),
        ("tool, mechanism, technology", r"strument|dispositiv|meccanism|congegno|attrezz|macchinario|tecnolog|lavatrice|macchina da scrivere|apparecchio|fotografica|aeroplani|arma|meccanico"),
    ],
    "occupazione": [
        ("seizure, military occupation", r"presa|confisca|invasion|dominio|dominazione|militar|controll|nazista|appropriazione|territorio"),
        ("work, employment", r"lavor|impiego|mestier|braccianti|professione|posti di"),
        ("activity, business in hand", r"attività|impegn|incombenz|affanni|mansion|assorbimento|insegnamento|compiti"),
    ],
    "operai": [
        ("workers of the Gospel", r"mission|sacerdot|clero|predicator|ecclesiastic|vigna|evangel|ministr|ordini religiosi|vangelo|\bmesse\b|apostol|bibbie|opera religiosa"),
        ("manual and wage workers", r"lavorator|lavoro|lavorare|salariat|operai[ae]|ceto|mestiere|fabbric"),
    ],
    "padrone": [
        ("employer, owner, head of a house", r"datore|proprietari[oi] (dei|dell|privato|o |della|di uno)|^proprietario|impresa|capo della casa|capofamiglia|domestic|schiavo|possiede servi|sui servi|impresario|presso cui|padroni|proprietà|proprietari terrieri"),
        ("in control, master of oneself", r"controll|dominar|dominatore|domina\b|sé stess|se stess|autonom|artefice|liberi di decidere|capace|capo delle proprie|esperto|abile|sicuro|chi (comanda|detiene il potere|esercita)|governa"),
        ("lord: God, Christ, a ruler", r"\bdio\b|cristo|signore|sovrano|messe|maestro"),
    ],
    "povertà": [
        ("renunciation, evangelical poverty", r"rinunci|distacc|spogliazione|evangelic|semplicità|in spirito|ideale|vita frugale|austera|privilegi divini|distaccamento"),
        ("material want", r"mancanz|indigenza|miseria|scarsità|privazione|priva di|condizione (economica|umile)|malnutrizione|assenza di beni|bisogno"),
    ],
    "professione": [
        ("religious vows", r"\bvot[io]\b|monastic|ordine religioso|noviziato|regola religiosa|consigli evangelici|perfezione|consacrazione|nell’ordine"),
        ("profession of faith", r"fede|religion|vangelo|cattolic|cristian|testimonianza|amore verso gesù|adorazione"),
        ("trade, occupation", r"mestiere|lavor|attività|carriera|medico|giurista|sanitari|occupazione|impiego"),
    ],
    "responsabilità": [
        ("blame", r"colp"),
        ("answerability for acts", r"rispondere|imputabilità"),
        ("a charge or office", r"incarico|incarichi|governo|missione|ministero|ufficio|pontificato|potestà|funzioni"),
        ("moral or social duty", r"dover|obblig|consapevolezza|impegno"),
    ],
    "servile": [
        ("manual work", r"lavoro|manuale"),
        ("deference to fashion and ideas", r"opinion|moda|idee|ideolog|acritic|conformist|imitativ|filosofi|critic|autonomia di giudizio|dominante"),
        ("slavery, the slave's fear", r"schiav|faraone|egitto|paura|timoroso|servi\b|servo"),
        ("submission, other", r"sottomess|sottomissione|sottomette|ossequi|subordina|umil|passiv|degradante|dignità|dipenden"),
    ],
    "silenzio": [
        ("leaving unsaid, not speaking out", r"omission|omettere|omess|tacere|taciut|taccio|tacita|menzion|mancanza di (attenzione|denuncia|informazioni)|assenza di protesta|ignora|trascura|senza intervenire|inerzia|zittire|segretezza|sospensione"),
        ("silenced Church", r"persegui|repressione|oppressione|costrett|mancanza della legittima libertà"),
        ("discretion", r"discre|riservatezza|senza (clamore|celebrazioni|esternare)|assenza di clamore|riserbo"),
        ("quiet, recollection", r"quiete|raccogli|rumor|suoni|frastuono|tranquillità|contemplaz|adorazione|ascolt|interior|solitudine|pausa|isolamento|assenza di (parole|distrazioni)|vita nascosta|riflessione|senza pronunciare|mancanza di parole"),
    ],
    "sorelle": [
        ("women religious", r"\breligiose\b|suore|monache|consorelle|consacrat|congregazion|istituto religioso|francescana"),
        ("sisters by birth", r"vincolo familiare|parentela, nate|figlie femmine|familiari femmine|ruolo di sorella"),
        ("women addressed with the brothers", r"donne|membri|credenti|fedeli|compagne|persone di sesso femminile"),
        ("figurative: churches, cities, arts", r"chies[ae]|diocesi|città|arti\b|nazioni|affini|legate|inseparabili|simili"),
    ],
    # words supported only on the pontificate partition
    "denaro": [
        ("wealth, as attachment or power", r"ricchezz|attaccamento"),
        ("money, plainly", r"soldi|moneta|offerta|denaro"),
    ],
    "dipendere": [
        # 6 Dec: "subordinat" moved to the second sense. The generator opens "Essere subordinato o soggetto a una
        # condizione" for "determined by", and the first pattern counted it as an authority (4 -> 15 of 25 on
        # Francis -> Leo XIV, 3 -> 8 after the fix).  Tried in the listed order (PRIORITY).
        ("to be under an authority or employer", r"sottopost|autorità|controllo|servizio|capo ente|gerarchic|orario|assegno"),
        ("to be determined by, to rest on", r"determinat|condizionat|causat|legat|fondat|affidamento|bisogno|possibilità|subordinat|soggett"),
    ],
    "fabbrica": [
        ("the Fabbrica of a cathedral or basilica", r"duomo|basilica|\bente\b|cantiere|campanile|istituzione"),
        ("factory", r"stabiliment|industri|lavor|opificio|produ|fabbriche|azienda|fonderie"),
    ],
    "moglie": [
        ("the wife of a named person", r"consorte (del|di|dell)|sposa di|di nikos|di lot\b|moglie dell|con lui|con chi parla|madre dei cinque|sposa del diacono"),
        ("the Church as bride", r"chiesa"),
        ("a wife, in marriage in general", r"donna|coniuge|spos[ai]|matrimonio|consorte"),
    ],
    "poveri": [
        ("the poor in spirit, the humble", r"spirito di povertà|in spirito|umil|distacco|fiducia in dio|scelgono|cristo povero|aperti|semplicità"),
        ("poor countries", r"paesi|popolazioni|economicamente svantaggiati"),
        ("people in need", r"bisogn|priv[ei]|pover|difficoltà|abbandonati|miseria|indigent"),
    ],
    "proprietà": [
        ("a characteristic, propriety", r"caratteristic|appropriatezza|precisione|qualità|maniere|compito"),
        ("ownership, what is owned", r"possess|diritto|beni|apparten|possed|destinazione"),
    ],
    "sussidiarietà": [
        ("within the Church: autonomy, mutual help", r"chies|ecclesi|episcopat|autonomi|aiuto|sostegno|libertà|delega"),
        ("a higher level acts only when a lower cannot", r"interven|livell|decisioni|poteri pubblici|stato"),
    ],
    "terra": [
        ("the Holy Land, the promised land", r"santa|promessa|israele|babilones"),
        ("soil, land to cultivate", r"coltiv|suolo|seppellisce|ambiente naturale|risorse"),
        ("a country, region or homeland", r"paese|patria|nazion|polonia|bolivia|regione|diocesi|continente|terre\b|territorio"),
        ("the world, the earth", r"mondo|pianeta|umanità|terren|creato|dono di dio"),
    ],
    "usura": [
        ("wear by time or use", r"logor|consum|deteriora|consunzione"),
        ("the adverb, abundantly", r"abbondan"),
        ("loan at excessive interest", r"prestit|interess"),
    ],
}

# (word, source epoch of the supported flag) -> what changed, one line, no numbers (the counts carry them)
CHANGE = {
    ("amministratore", "1800_1890"): "The administrator of a diocese gives way to the manager of goods and public affairs.",
    ("occupazione", "1800_1890"): "Seizure is most of the early cell. Work and daily business are most of the later one.",
    ("operai", "1800_1890"): "Workers of the Gospel are the larger share before 1891, wage workers after.",
    ("professione", "1800_1890"): "Faith and vows give way to a trade as the most frequent sense.",
    ("responsabilità", "1800_1890"): "A charge held and answerability for acts give way to moral and social duty.",
    ("economia", "1891_1958"): "The economic system gives way to the economy of salvation.",
    ("fortuna", "1891_1958"): "Wealth gives way to privilege, as in \\emph{la fortuna di}.",
    ("fratelli", "1891_1958"): "The bishops addressed give way to fellow believers.",
    ("padrone", "1891_1958"): "The employer gives way to the one in control, often of himself.",
    ("silenzio", "1891_1958"): "Leaving a thing unsaid gives way to quiet and recollection.",
    ("usura", "1891_1958"): "The loan is gone from the later cell.",
    ("accesso", "1959_1978"): "Access to goods, services and work gains. Entry and admission lose.",
    ("altissimi", "1959_1978"): "The adjective loses to the divine title, the Most High.",
    ("autorità", "1959_1978"): "Power gives way to the office-holders greeted in an address.",
    ("capitale", "1959_1978"): "The adjective gives way to the capital city. Wealth keeps its share.",
    ("dignità", "1959_1978"): "Rank and the worth of a calling lose to the worth of the human person.",
    ("dipendenza", "1959_1978"): "Subordination to church authority loses. Addiction, interdependence and economic dependence gain.",
    ("diritto", "1959_1978"): "Law as a body of norms loses to a right as what is due.",
    ("economia", "1959_1978"): "The economy of salvation loses. The economic system is again the larger share.",
    ("efficienza", "1959_1978"): "The Church's work loses to economic and productive efficiency. The split is loose.",
    ("governo", "1959_1978"): "The government of the Church gives way to the government of a state.",
    ("occupazione", "1959_1978"): "Military occupation returns and employment gains. Daily business loses.",
    ("povertà", "1959_1978"): "Evangelical poverty gives way to material want as the larger share.",
    ("servile", "1959_1978"): "Deference to fashionable ideas is gone. The later cell is slavery.",
    ("sorelle", "1959_1978"): "Women religious and figurative sisters give way to the women addressed beside the brothers.",
    ("usura", "1959_1978"): "The loan is back, beside the wear.",
    ("abuso", "1979_2012"): "Misuse of a thing gives way to harm done to a person.",
    ("classi", "1979_2012"): "Social classes lose. Procurement categories and ranks of believers appear.",
    ("concorrenza", "1979_2012"): "Rivalry loses. Competition in public contracts appears.",
    ("distanza", "1979_2012"): "The interval of time is nearly gone. Separation gains, and remote attendance appears.",
    ("economia", "1979_2012"): "The economy of salvation is gone. The finances of the Holy See appear.",
    ("fortuna", "1979_2012"): "Privilege loses and wealth gains.",
    ("legge", "1979_2012"): "The law of God loses. The Jewish law and its teachers gain.",
    ("macchina", "1979_2012"): "The tool loses to the car.",
}

# Pontificate run: (word, source reign) -> what changed
CHANGE_POPES = {
    ("denaro", "1939_pius_xii"): "Plain money gives way to wealth as an attachment or a power. Both cells are thin.",
    ("capitale", "1958_john_xxiii"): "Invested wealth gives way to the adjective.",
    ("distanza", "1958_john_xxiii"): "The interval of time gives way to separation.",
    ("economia", "1958_john_xxiii"): "The economic system loses and the economy of salvation appears.",
    ("proprietà", "1958_john_xxiii"): "Ownership loses to a characteristic, a second use of the form.",
    ("sussidiarietà", "1958_john_xxiii"): "The principle about the state is applied inside the Church. Both cells are thin.",
    ("altissimi", "1963_paul_vi"): "The adjective loses to the divine title.",
    ("autorità", "1963_paul_vi"): "Power gives way to the office-holders greeted.",
    ("capitale", "1963_paul_vi"): "The adjective gives way to the capital city.",
    ("dignità", "1963_paul_vi"): "Rank and the worth of a calling lose to the worth of the human person.",
    ("diritto", "1963_paul_vi"): "Law as a body of norms loses a little. The move is small.",
    ("efficienza", "1963_paul_vi"): "The Church's work loses to economic efficiency. The split is loose.",
    ("fabbrica", "1963_paul_vi"): "The Fabbrica of the cathedral loses to the factory.",
    ("governo", "1963_paul_vi"): "The government of the Church gives way to that of a state.",
    ("occupazione", "1963_paul_vi"): "Daily business loses. Employment gains and military occupation returns.",
    ("padrone", "1963_paul_vi"): "The one in control loses to the lord.",
    ("servile", "1963_paul_vi"): "Deference to fashionable ideas is gone. The later cell is slavery.",
    ("sorelle", "1963_paul_vi"): "Women religious and figurative sisters lose to the women addressed.",
    ("usura", "1963_paul_vi"): "The loan is back, beside the wear.",
    ("economia", "1978_john_paul_ii"): "The economy of salvation loses to the economic system.",
    ("fabbrica", "1978_john_paul_ii"): "The later cell is thin, and most of it is the Fabbrica of St Peter's.",
    ("fortuna", "1978_john_paul_ii"): "Privilege loses to lot and chance.",
    ("moglie", "1978_john_paul_ii"): "The wife in marriage in general loses to the wife of a named person.",
    ("poveri", "1978_john_paul_ii"): "The poor in spirit lose to people in need. The move is small.",
    ("terra", "1978_john_paul_ii"): "No sense gains or loses that I can name.",
    ("capitale", "2005_benedict_xvi"): "The capital city loses. Wealth and the adjective gain a little.",
    ("economia", "2005_benedict_xvi"): "The finances of the Holy See appear.",
    ("dipendere", "2013_francis"): "Being under an authority or an employer gains, partly through fragments of staff regulations. The move is small.",
    ("macchina", "2013_francis"): "The car is gone. Artificial intelligence and computing gain.",
}

# Theological control words named in chapter 6 (definitions_epochs_controls_theo.csv), all six epochs
CONTROL_SENSES = {
    "croce": [
        ("a proper name", r"\bnome\b|giovanni della croce|paolo della croce|croce rossa"),
        ("the cross of Christ, its sign", r"cristo|gesù|simbolo|segno|segnale|patibolo|sacrificio|redenz|redent|supplizio|reliquia|strumento|martirio|calvario|oggetto liturgico"),
        ("suffering borne", r"sofferenz|dolor|prove|prova|peso|difficoltà|mortificazione|rinnegamento|penitenza|umiliazione"),
    ],
    "inferno": [
        ("Dante's Inferno", r"dante|commedia|cantica|lucifero"),
        ("the powers of evil against the Church", r"potenze|potere del male|forze (del male|avverse|nemiche|spirituali|demoniache)|il male|regno del male|non prevarranno"),
        ("place or state of damnation", r"dannazione|dei morti|punizion|aldilà|separazione da dio|rifiuto definitivo|peccato|tormento definitivo|abissi|realtà ultime"),
        ("a hell on earth", r"sofferenz|condizione|situazion|vita|guerra|persecuzion|ambiente|tormento|orrore|convivenza|vuoto|luogo|mondo|baratro|schiavitù"),
    ],
    "messa": [
        ("the harvest (messe)", r"raccolto|\bmesse\b"),
        ("putting into effect (messa in opera)", r"attuazione|collocat|mess[ao] in|realizzazione|applicazione"),
        ("the Mass", r"eucarist|celebrazione|liturg|sacrificio|\brito\b|messa|funzione|sacrament|culto|cerimonia|preghiera|mistero pasquale"),
    ],
    "spirito": [
        ("the Holy Spirit", r"spirito (santo|di dio|del signore|di cristo)|trinità|paraclito|persona divina|forza divina|presenza divina|^santo|consolatore|soffio divino|divino animatore|dio stesso|forza d’amore di dio|ispirazione divina|dono dello spirito"),
        ("attitude, mind, the inner person", r"atteggiamento|disposizione|animo|anima|mente|mentalità|interior|orientamento|intelletto|modo di pensare|coscienza|dimensione|concezione|valori|sentimento|ideale"),
    ],
}
CONTROL_PRIORITY = {"inferno", "messa", "croce"}

# words classified in the listed order instead of by earliest match
PRIORITY = {"economia", "classi", "capitale", "sorelle", "dipendenza", "legge", "padrone", "silenzio", "servile",
            "responsabilità", "amministratore", "governo", "accesso", "concorrenza", "fortuna", "fratelli",
            "dignità", "efficienza", "macchina",
            "moglie", "poveri", "terra", "sussidiarietà", "fabbrica", "dipendere"}

# cells counted beyond the two sides of a supported flag (named in the chapter text)
EXTRA_CELLS = {"occupazione": EPOCHS, "usura": EPOCHS[1:5], "macchina": EPOCHS[3:]}


def classify(word, text, senses=None, priority=None):
    senses = SENSES if senses is None else senses
    priority = PRIORITY if priority is None else priority
    t = str(text).lower()
    best, pos = "other", None
    for label, pat in senses[word]:
        m = re.search(pat, t)
        if m is None:
            continue
        if word in priority:
            return label
        if pos is None or m.start() < pos:
            best, pos = label, m.start()
    return best


def supported_pairs(run_dir=K50):
    kf = pd.read_csv(os.path.join(run_dir, "stress_kfloor.csv"))
    k = kf[kf.sig_full_floor & kf.sig_matched_floor]
    return [(r.word, r.src, r.dst) for r in k.itertuples()]


def sense_counts_popes():
    """Same counts for the supported flags of the pontificate run (cells are reigns, no control words)."""
    d = pd.read_csv(os.path.join(POPES, "definitions_epochs.csv"))
    cells = set()
    for w, s, t in supported_pairs(POPES):
        cells.update([(w, s), (w, t)])
    rows = []
    for w, e in sorted(cells):
        g = d[(d.word == w) & (d.epoch == e)]
        lab = g.definition_clean.map(lambda x: classify(w, x))
        for label in [s for s, _ in SENSES[w]] + ["other"]:
            rows.append(dict(set="target", word=w, epoch=e, n=len(g), sense=label, count=int((lab == label).sum())))
    return pd.DataFrame(rows)


def sense_counts():
    """Long table: word, epoch, n, sense, count, for every cell on either side of a supported flag."""
    d = pd.read_csv(os.path.join(K50, "definitions_epochs.csv"))
    cells = set()
    for w, s, t in supported_pairs():
        cells.update([(w, s), (w, t)])
    for w, eps in EXTRA_CELLS.items():
        cells.update((w, e) for e in eps)
    rows = []
    for w, e in sorted(cells, key=lambda c: (c[0], EPOCHS.index(c[1]))):
        g = d[(d.word == w) & (d.epoch == e)]
        if g.empty:
            continue
        lab = g.definition_clean.map(lambda x: classify(w, x))
        for label in [s for s, _ in SENSES[w]] + ["other"]:
            rows.append(dict(set="target", word=w, epoch=e, n=len(g), sense=label, count=int((lab == label).sum())))
    c = pd.read_csv(os.path.join(K50, "definitions_epochs_controls_theo.csv"))
    for w in CONTROL_SENSES:
        for e in EPOCHS:
            g = c[(c.word == w) & (c.epoch == e)]
            if g.empty:
                continue
            lab = g.definition_clean.map(lambda x: classify(w, x, CONTROL_SENSES, CONTROL_PRIORITY))
            for label in [s for s, _ in CONTROL_SENSES[w]] + ["other"]:
                rows.append(dict(set="control", word=w, epoch=e, n=len(g), sense=label, count=int((lab == label).sum())))
    return pd.DataFrame(rows)


def main():
    args = sys.argv[1:]
    d = pd.read_csv(os.path.join(K50, "definitions_epochs.csv"))
    ctl = pd.read_csv(os.path.join(K50, "definitions_epochs_controls_theo.csv"))

    def label_of(w, x):
        if w in CONTROL_SENSES:
            return classify(w, x, CONTROL_SENSES, CONTROL_PRIORITY)
        return classify(w, x)

    if args[:1] == ["--show"]:
        w = args[1]
        eps = args[2:] or EPOCHS
        src = ctl if w in CONTROL_SENSES else d
        for e in eps:
            g = src[(src.word == w) & (src.epoch == e)]
            print(f"## {w} {e} n={len(g)}")
            for x in g.definition_clean:
                print(f"  [{label_of(w, x)[:14]:14s}] {x[:95]}")
        return
    c = sense_counts()
    c.to_csv(OUT, index=False)
    print(f"wrote {os.path.relpath(OUT, ROOT)}  ({c[['word', 'epoch']].drop_duplicates().shape[0]} cells)")
    for (w, e), g in c.groupby(["word", "epoch"], sort=False):
        print(f"{w:15s} {e}  n={g.n.iloc[0]:2d}  " + ", ".join(f"{r.sense} {r['count']}" for _, r in g.iterrows() if r["count"]))
    if "--other" in args:
        cells = c[["word", "epoch"]].drop_duplicates()
        for w, e in cells.itertuples(index=False):
            src = ctl if w in CONTROL_SENSES else d
            g = src[(src.word == w) & (src.epoch == e)]
            oth = [x for x in g.definition_clean if label_of(w, x) == "other"]
            if oth:
                print(f"## other: {w} {e}")
                for x in oth:
                    print("   ", x[:100])


if __name__ == "__main__":
    main()
