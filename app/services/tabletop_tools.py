from dataclasses import dataclass
import json
import os
import re
import secrets
from typing import Dict, List, Optional, Tuple
import unicodedata
import urllib.request

from app.schemas import AskIgnisResponse, IgnisExpression, SpeechSegment
from app.services.semantic_nlp import normalize_colloquial_pt, phonetic_key, string_similarity

FIVETOOLS_NAMES_URLS = (
    "https://raw.githubusercontent.com/5etools-mirror-3/5etools-src/main/data/names.json",
    "https://raw.githubusercontent.com/5etools-mirror-3/5etools-2014-src/main/data/names.json",
)

DICE_ROLL_OPENER = "Resultado"

MAX_DICE_COUNT = 100
MAX_DICE_SIDES = 1_000_000_000
MAX_DICE_MODIFIER = 1_000_000_000

WORD_NUMBERS: Dict[str, int] = {
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
    "dez": 10,
    "doze": 12,
    "vinte": 20,
    "cem": 100,
}

WORD_NUMBER_PATTERN_PART = r"(?:\d{1,9}|um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez|doze|vinte|cem)"

DICE_INTERROGATIVE_GUARD_PATTERN = re.compile(
    r"^\s*(?:como|quando|onde|qual|quais|por\s*que|porque|quem|o\s+que|quanto|quantos)\b"
    r"|\b(?:como\s+funciona|qual\s+a\s+regra|quais\s+as\s+regras|no\s+app|no\s+aplicativo|no\s+painel|na\s+plataforma|bandeja\s+de\s+dados|dados\s+3d|skin\s+de\s+dado|aparencia\s+dos\s+dados)\b",
    re.IGNORECASE,
)

ADVANTAGE_SUFFIX_PART = r"(?:\s*(?:com\s+)?(?P<adv>desvantagem|vantagem))?"

DIRECT_DICE_NOTATION_PATTERN = re.compile(
    r"^\s*(?:(?:/?(?:roll|r)|ignis|mestre(?:\s+da\s+forja)?|forja|por\s+favor|pfv)[\s,!.:;-]*)*"
    r"(?P<count>\d{1,3})?d(?P<sides>\d{1,9})"
    r"(?:(?P<keep_mode>kh|kl)(?P<keep_val>\d{1,3}))?"
    r"(?:\s*(?P<mod_sign>[+-])\s*(?P<mod_val>\d{1,9}))?"
    + ADVANTAGE_SUFFIX_PART
    + r"(?:[\s,!.:;-]*(?:pra\s+mim|para\s+mim|por\s+favor|pfv|ai|aqui|agora|ignis|mestre))*\s*[?!.]*\s*$",
    re.IGNORECASE,
)

ROLL_COMMAND_VERB_PATTERN = re.compile(
    r"\b(?:rola|rolar|role|joga|jogar|jogue|lanca|lancar|lance|sorteia|sortear|sorteie|gira|girar|gire|tira|tirar|tire|roll)\b",
    re.IGNORECASE,
)

INLINE_DICE_NOTATION_PATTERN = re.compile(
    r"\b(?:(?P<word_count>um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez)\s+)?"
    r"(?P<count>\d{1,3})?d(?P<sides>\d{1,9})"
    r"(?:(?P<keep_mode>kh|kl)(?P<keep_val>\d{1,3}))?"
    r"(?:\s*(?:com\s+)?(?P<mod_sign>[+-]|mais|menos)\s*(?P<mod_val>\d{1,9}))?(?=\b|\s|$|[?!.,])",
    re.IGNORECASE,
)

NATURAL_DICE_SIDES_PATTERN = re.compile(
    rf"\b(?:(?P<count>{WORD_NUMBER_PATTERN_PART})\s+)?dados?\s+(?:(?:de|d)\s+)?"
    rf"(?P<sides>{WORD_NUMBER_PATTERN_PART})"
    r"(?:\s*(?:lados?|faces?))?"
    r"(?:\s*(?:com\s+)?(?P<mod_sign>[+-]|mais|menos)\s*(?P<mod_val>\d{1,9}))?\b",
    re.IGNORECASE,
)

NATURAL_RANGE_ROLL_PATTERN = re.compile(
    r"\b(?:um\s+numero\s+|numero\s+|valor\s+|dado\s+)?(?:entre|de)\s+1\s+(?:e|a|ate)\s+(?P<sides>\d{1,9})\b",
    re.IGNORECASE,
)

GENERIC_DICE_REQUEST_PATTERN = re.compile(
    r"\b(?:rola|rolar|role|joga|jogar|jogue|lanca|lancar|lance|sorteia|sortear|sorteie|gira|girar|gire|tira|tirar|tire)\s+"
    r"(?:(?:um|uma|o|meu|esse)\s+)?dado\b",
    re.IGNORECASE,
)

ATTRIBUTE_ROLL_PATTERN = re.compile(
    r"^\s*(?:(?:oi|ola|ei|ignis|mestre|por\s+favor|pfv)[\s,!.:;-]*)*"
    r"(?:(?:pode|poderia|consegue)\s+)?"
    r"(?:me\s+)?"
    r"(?:(?:rola|rolar|role|gera|gerar|gere|sorteia|sortear|sorteie|joga|jogar|jogue|tira|tirar|tire)\s+(?:(?:os|meus|uns|os\s+meus|os\s+dados\s+de)\s+)?)?"
    r"atributos?(?:\s+4d6)?(?:\s+(?:de\s+ficha|da\s+ficha|do\s+(?:meu\s+)?personagem|para\s+(?:o\s+)?(?:meu\s+)?personagem))?"
    r"(?:[\s,!.:;-]*(?:pra\s+mim|para\s+mim|por\s+favor|pfv|ai|aqui|agora|ignis|mestre))*\s*[?!.]*\s*$",
    re.IGNORECASE,
)

DROP_LOWEST_PATTERN = re.compile(
    r"\b(?:descartando|tirando|removendo|sem)\s+o\s+menor\b",
    re.IGNORECASE,
)

ADVANTAGE_WORD_PATTERN = re.compile(r"\b(?P<adv>desvantagem|vantagem)\b", re.IGNORECASE)

COIN_FLIP_PATTERN = re.compile(
    r"^\s*(?:(?:oi|ola|ei|ignis|mestre|por\s+favor|pfv)[\s,!.:;-]*)*"
    r"(?:(?:pode|poderia|consegue)\s+)?"
    r"(?:(?:(?:joga|jogar|jogue|rola|rolar|role|lanca|lancar|lance|gira|girar|gire|sorteia|sortear|sorteie|tira|tirar|tire|faz|fazer|decide|decidir)\s+(?:no\s+)?)?cara\s+ou\s+coroa"
    r"|(?:joga|jogar|jogue|rola|rolar|role|lanca|lancar|lance|gira|girar|gire|sorteia|sortear|sorteie|tira|tirar|tire|flip)\s+(?:uma\s+|a\s+)?moeda"
    r"|flip\s+a\s+coin)"
    r"(?:[\s,!.:;-]*(?:pra\s+mim|para\s+mim|por\s+favor|pfv|ai|aqui|agora|ignis|mestre))*\s*[?!.]*\s*$",
    re.IGNORECASE,
)

TURN_ORDER_PATTERN = re.compile(
    r"^\s*(?:(?:oi|ola|ei|ignis|mestre|por\s+favor|pfv)[\s,!.:;-]*)*"
    r"(?:(?:pode|poderia|consegue)\s+)?"
    r"(?:me\s+)?"
    r"(?:(?:sorteia|sortear|sorteie|define|definir|defina|gera|gerar|gere|embaralha|embaralhar|embaralhe|faz|fazer|monta|montar|qual)\s+(?:a\s+)?)?"
    r"(?:ordem\s+(?:de\s+turno|de\s+iniciativa|dos\s+jogadores|da\s+mesa|entre)|embaralha(?:r)?\s*(?:os\s+nomes|a\s+ordem)?)"
    r"(?:\s+(?:pra\s+mim|para\s+mim|ai|aqui))?"
    r"(?:\s*(?:entre|de|para|:|-)\s*|\s+)(?P<items>.+?)\s*[?!.]*\s*$",
    re.IGNORECASE,
)

PICK_OPTION_PATTERN = re.compile(
    r"^\s*(?:(?:oi|ola|ei|ignis|mestre|por\s+favor|pfv)[\s,!.:;-]*)*"
    r"(?:(?:pode|poderia|consegue|me\s+ajuda\s+a\s+decidir)\s+)?"
    r"(?:me\s+)?"
    r"(?:"
    r"quem\s+(?:come[cç]a|vai\s+primeiro|joga\s+primeiro)(?:\s+(?:pra\s+mim|para\s+mim|ai))?(?:\s+entre|\s*:|\s*-|\s+)"
    r"|(?:sorteia|sortear|sorteie|escolhe|escolher|escolha|decide|decidir|decida)\s+(?:(?:pra\s+mim|para\s+mim|ai)\s+)?(?:um|uma|algu[eé]m\s+entre|entre|dentre)(?:\s*:|\s*-|\s+)"
    r"|(?:sorteia|sortear|sorteie|escolhe|escolher|escolha)\s*(?:\s+(?:pra\s+mim|para\s+mim|ai))?\s*:\s*"
    r")"
    r"(?P<items>.+?)\s*[?!.]*\s*$",
    re.IGNORECASE,
)

NAME_GENERATOR_PATTERN = re.compile(
    r"^\s*(?:(?:oi|ola|ei|ignis|mestre|por\s+favor|pfv)[\s,!.:;-]*)*"
    r"(?:"
    r"(?:(?:pode|poderia|consegue|voce\s+pode|vc\s+pode|voce\s+tem|vc\s+tem|me\s+ajuda\s+(?:com|a\s+(?:escolher|criar|achar|pensar\s+em)))\s+)?"
    r"(?:me\s+)?"
    r"(?:gera(?:r)?|gere|cria(?:r)?|crie|inventa(?:r)?|invente|suger(?:e|ir)|sugira|sorteia|sortear|sorteie|escolh(?:e|er|a)|fala(?:r)?|fale|diz|diga|manda(?:r)?|mande|da|dar|de|quero|queria|preciso(?:\s+de)?|tem|tens|teria|qual(?:\s+seria)?)"
    r"(?:\s+(?:pra\s+mim|para\s+mim|ai|aqui))?"
    r"(?:\s+(?:um|uma|uns|umas|algum|alguma|alguns|algumas))*"
    r"(?:\s+(?:bom|boa|bons|boas|legal|legais|bacanas?|maneiros?|criativos?|criativas?|aleatorios?|aleatorias?))*"
    r"(?:\s+(?:ideias?|sugest(?:ao|oes)|op(?:cao|coes)|exemplos?|inspirac(?:ao|oes))(?:\s+(?:legal|legais|boas?|bons))?\s+(?:de|para|pra)\s+)?"
    r"\s*|"
    r"(?:me\s+ajuda\s+(?:com|a\s+(?:escolher|criar|achar|pensar\s+em))\s+)?"
    r"(?:(?:um|uma|uns|umas|algum|alguma|alguns|algumas|bom|boa|bons|boas)\s+)*"
    r"(?:(?:ideias?|sugest(?:ao|oes)|op(?:cao|coes)|exemplos?|inspirac(?:ao|oes))\s+(?:de|para|pra)\s+)?"
    r"|"
    r"(?:que|qual)\s+(?=(?:bom\s+|boa\s+)?nomes?\b)"
    r")"
    r"(?:(?:um|uma|uns|umas|bom|boa|bons|boas)\s+)*"
    r"nomes?\s*"
    r"(?:(?:eu\s+)?(?:coloco|ponho|dou|uso|boto|escolho)\s+)?"
    r"(?:(?:bom|boa|bons|boas|legal|legais|bacanas?|maneiros?|epicos?|epicas?|criativos?|criativas?|diferentes?|aleatorios?|aleatorias?|qualquer)\s+)*"
    r"(?:(?P<pre_gender>masculinos?|femininos?)\s+)?"
    r"(?:(?:de|do|da|dos|das|para|pra|pro|no|na|em)\s+)+"
    r"(?:(?:um|uma|o|a|meu|minha|novo|nova|outro|outra)\s+)*"
    r"(?:(?:personagem|npc|heroi|aventureiro)\s+(?:(?:que\s+e\s+(?:um\s+|uma\s+)?)|de\s+|da\s+raca\s+)?)?"
    r"(?P<category>(?:taverna|taberna|estalagem|estalagens|anao|anoes|ana|dwarf|dwarves|elfo|elfa|elf|orc|meio-orc|half-orc|goblin|halfling|hobbit|gnomo|gnoma|gnome|draconato|draconata|dragonborn|tiefling|gith|githyanki|githzerai|lizardfolk|povo-lagarto|homem-lagarto|golias|goliath|tabaxi|aarakocra|centauro|centaura|centaur|changeling|metamorfo|kalashtar|kenku|leonino|leonina|leonin|loxodonte|loxodon|minotauro|minotaura|minotaur|satiro|satyr|tortle|tritao|tritoes|triton|warforged|forjados?\s+belicos?|cidade|vila|reino|masmorra|npc|personagem|personagens|humano|humana|human|aventureiro|mago|guerreiro|ladino|bardo|clerigo|paladino)s?)"
    r"(?:\s+(?P<post_gender>masculinos?|femininos?|virtude|cl[aã]))?"
    r"(?:[\s,!.:;-]*(?:pra\s+mim|para\s+mim|por\s+favor|pfv|ai|aqui|agora|ignis|mestre))*\s*[?!.]*\s*$",
    re.IGNORECASE,
)

TAVERN_PREFIXES = (
    "O Javali",
    "O Dragão",
    "O Martelo",
    "A Bigorna",
    "O Cálice",
    "O Corvo",
    "A Lanterna",
    "O Escudo",
    "O Barril",
    "A Espada",
    "O Grifo",
    "A Brasa",
)

TAVERN_SUFFIXES = (
    "de Bronze",
    "Dourado",
    "Caolho",
    "Enferrujado",
    "Fumegante",
    "da Meia-Noite",
    "Sorridente",
    "de Carvalho",
    "das Cinzas",
    "do Viajante",
    "Prateado",
    "Carmesim",
)


@dataclass
class RaceNamePool:
    label: str
    male: List[str]
    female: List[str]
    surnames: List[str]
    extras: List[str]
    format_style: str = "full"


RACE_NAME_POOLS: Dict[str, RaceNamePool] = {
    "anao": RaceNamePool(
        label="anão",
        male=["Adrik", "Alberich", "Baern", "Barendd", "Beloril", "Brottor", "Dain", "Dalgal", "Darrak", "Delg", "Duergath", "Dworic", "Eberk", "Einkil", "Elaim", "Erias", "Fallond", "Fargrim", "Gardain", "Gilthur", "Gimgen", "Gimurt", "Harbek", "Kildrak", "Kilvar", "Morgran", "Morkral", "Nalral", "Nordak", "Nuraval", "Oloric", "Olunt", "Orsik", "Oskar", "Rangrim", "Reirak", "Rurik", "Taklinn", "Thoradin", "Thorin", "Thradal", "Tordek", "Traubon", "Travok", "Ulfgar", "Uraim", "Veit", "Vonbin", "Vondal", "Whurbin"],
        female=["Anbera", "Artin", "Audhild", "Balifra", "Barbena", "Bardryn", "Bolhild", "Dagnal", "Dariff", "Delre", "Diesa", "Eldeth", "Eridred", "Falkrunn", "Fallthra", "Finellen", "Gillydd", "Gunnloda", "Gurdis", "Helgret", "Helja", "Hlin", "Ilde", "Jarana", "Kathra", "Kilia", "Kristryd", "Liftrasa", "Marastyr", "Mardred", "Morana", "Nalaed", "Nora", "Nurkara", "Oriff", "Ovina", "Riswynn", "Sannl", "Therlin", "Thodris", "Torbera", "Tordrid", "Torgga", "Urshar", "Valida", "Vistra", "Vonana", "Werydd", "Whurdred", "Yurgunn"],
        surnames=["Aranore", "Balderk", "Battlehammer", "Bigtoe", "Bloodkith", "Bofdann", "Brawnanvil", "Brazzik", "Broodfist", "Burrowfound", "Caebrek", "Daerdahk", "Dankil", "Daraln", "Deepdelver", "Durthane", "Eversharp", "Fallack", "Fireforge", "Foamtankard", "Frostbeard", "Glanhig", "Goblinbane", "Goldfinder", "Gorunn", "Graybeard", "Hammerstone", "Helcral", "Holderhek", "Ironfist", "Loderr", "Lutgehr", "Morigak", "Orcfoe", "Rakankrak", "Ruby-Eye", "Rumnaheim", "Silveraxe", "Silverstone", "Steelfist", "Stoutale", "Strakeln", "Strongheart", "Thrahak", "Torevir", "Torunn", "Trollbleeder", "Trueanvil", "Trueblood", "Ungart"],
        extras=["Ashlord", "Battlegore", "Doomfist", "Earthlord", "Firetamer", "Knifemind", "Mindeater", "Necksnapper", "Orehammer", "Runehammer", "Thundermaster", "Underearth"],
    ),
    "elfo": RaceNamePool(
        label="elfo",
        male=["Adran", "Aelar", "Aerdeth", "Ahvain", "Aramil", "Arannis", "Aust", "Azaki", "Beiro", "Berrian", "Caeldrim", "Carric", "Dayereth", "Dreali", "Efferil", "Eiravel", "Enialis", "Erdan", "Erevan", "Fivin", "Galinndan", "Gennal", "Hadarai", "Halimath", "Heian", "Himo", "Immeral", "Ivellios", "Korfel", "Lamlis", "Laucian", "Lucan", "Mindartis", "Naal", "Nutae", "Paelias", "Peren", "Quarion", "Riardon", "Rolen", "Soveliss", "Suhnae", "Thamior", "Tharivol", "Theren", "Theriatis", "Thervan", "Uthemar", "Vanuath", "Varis"],
        female=["Adrie", "Ahinar", "Althaea", "Anastrianna", "Andraste", "Antinua", "Arara", "Baelitae", "Bethrynna", "Birel", "Caelynn", "Chaedi", "Claira", "Dara", "Drusilia", "Elama", "Enna", "Faral", "Felosial", "Hatae", "Ielenia", "Ilanis", "Irann", "Jarsali", "Jelenneth", "Keyleth", "Leshanna", "Lia", "Maiathah", "Malquis", "Meriele", "Mialee", "Myathethil", "Naivara", "Quelenna", "Quillathe", "Ridaro", "Sariel", "Shanairla", "Shava", "Silaqui", "Sumnes", "Theirastra", "Thiala", "Tiaathque", "Traulam", "Vadania", "Valanthe", "Valna", "Xanaphia"],
        surnames=["Aloro", "Amakiir", "Amastacia", "Ariessus", "Arnuanna", "Berevan", "Caerdonel", "Caphaxath", "Casilltenirra", "Cithreth", "Dalanthan", "Eathalena", "Erenaeth", "Ethanasath", "Fasharash", "Firahel", "Floshem", "Galanodel", "Goltorah", "Hanali", "Holimion", "Horineth", "Iathrana", "Ilphelkiir", "Iranapha", "Koehlanna", "Lathalas", "Liadon", "Meliamne", "Mellerelel", "Mystralath", "Naïlo", "Netyoive", "Ofandrus", "Ostoroth", "Othronus", "Qualanthri", "Raethran", "Rothenel", "Selevarun", "Siannodel", "Suithrasas", "Sylvaranth", "Teinithra", "Tiltathana", "Wasanthi", "Withrethin", "Xiloscient", "Xistsrith", "Yaeldrin"],
        extras=[],
    ),
    "halfling": RaceNamePool(
        label="halfling",
        male=["Alton", "Ander", "Bernie", "Bobbin", "Cade", "Callus", "Corrin", "Dannad", "Danniel", "Eddie", "Egart", "Eldon", "Errich", "Fildo", "Finnan", "Franklin", "Garret", "Garth", "Gilbert", "Gob", "Harol", "Igor", "Jasper", "Keith", "Kevin", "Lazam", "Lerry", "Lindal", "Lyle", "Merric", "Mican", "Milo", "Morrin", "Nebin", "Nevil", "Osborn", "Ostran", "Oswalt", "Perrin", "Poppy", "Reed", "Roscoe", "Sam", "Shardon", "Tye", "Ulmo", "Wellby", "Wendel", "Wenner", "Wes"],
        female=["Alain", "Andry", "Anne", "Bella", "Blossom", "Bree", "Callie", "Chenna", "Cora", "Dee", "Dell", "Eida", "Eran", "Euphemia", "Georgina", "Gynnie", "Harriet", "Jasmine", "Jillian", "Jo", "Kithri", "Lavinia", "Lidda", "Maegan", "Marigold", "Merla", "Myria", "Nedda", "Nikki", "Nora", "Olivia", "Paela", "Pearl", "Pennie", "Philomena", "Portia", "Robbie", "Rose", "Saral", "Seraphina", "Shaena", "Stacee", "Tawna", "Thea", "Trym", "Tyna", "Vani", "Verna", "Wella", "Willow"],
        surnames=["Appleblossom", "Bigheart", "Brightmoon", "Brushgather", "Cherrycheeks", "Copperkettle", "Deephollow", "Elderberry", "Fastfoot", "Fatrabbit", "Glenfellow", "Goldfound", "Goodbarrel", "Goodearth", "Greenbottle", "Greenleaf", "High-hill", "Hilltopple", "Hogcollar", "Honeypot", "Jamjar", "Kettlewhistle", "Leagallow", "Littlefoot", "Nimblefingers", "Porridgepot", "Quickstep", "Reedfellow", "Shadowquick", "Silvereyes", "Smoothhands", "Stonebridge", "Stoutbridge", "Stoutman", "Sunmeadow", "Swiftwhistle", "Tallfellow", "Tealeaf", "Tenpenny", "Thistletop", "Thorngage", "Tosscobble", "Underbough", "Underfoot", "Warmwater", "Whispermouse", "Wildcloak", "Wildheart", "Wiseacre", "Wren"],
        extras=[],
    ),
    "gnomo": RaceNamePool(
        label="gnomo",
        male=["Alston", "Alvyn", "Anverth", "Arumawann", "Bilbron", "Boddynock", "Brocc", "Burgell", "Cockaby", "Crampernap", "Dabbledob", "Delebean", "Dimble", "Eberdeb", "Eldon", "Erky", "Fablen", "Fibblestib", "Fonkin", "Frouse", "Frug", "Gerbo", "Gimble", "Glim", "Igden", "Jabble", "Jebeddo", "Kellen", "Kipper", "Namfoodle", "Oppleby", "Orryn", "Paggen", "Pallabar", "Pog", "Qualen", "Ribbles", "Rimple", "Roondar", "Sapply", "Seebo", "Senteq", "Sindri", "Umpen", "Warryn", "Wiggens", "Wobbles", "Wrenn", "Zaffrab", "Zook"],
        female=["Abalaba", "Bimpnottin", "Breena", "Buvvie", "Callybon", "Caramip", "Carlin", "Cumpen", "Dalaba", "Donella", "Duvamil", "Ella", "Ellyjoybell", "Ellywick", "Enidda", "Lilli", "Loopmottin", "Lorilla", "Luthra", "Mardnab", "Meena", "Menny", "Mumpena", "Nissa", "Numba", "Nyx", "Oda", "Oppah", "Orla", "Panana", "Pyntle", "Quilla", "Ranala", "Reddlepop", "Roywyn", "Salanop", "Shamil", "Siffress", "Symma", "Tana", "Tenena", "Tervaround", "Tippletoe", "Ulla", "Unvera", "Veloptima", "Virra", "Waywocket", "Yebe", "Zanna"],
        surnames=["Albaratie", "Bafflestone", "Beren", "Boondiggles", "Cobblelob", "Daergel", "Dunben", "Fabblestabble", "Fapplestamp", "Fiddlefen", "Folkor", "Garrick", "Gimlen", "Glittergem", "Gobblefirn", "Gummen", "Horcusporcus", "Humplebumple", "Ironhide", "Leffery", "Lingenhall", "Loofollue", "Maekkelferce", "Miggledy", "Munggen", "Murnig", "Musgraben", "Nackle", "Ningel", "Nopenstallen", "Nucklestamp", "Offund", "Oomtrowl", "Pilwicken", "Pingun", "Quillsharpener", "Raulnor", "Reese", "Rofferton", "Scheppen", "Shadowcloak", "Silverthread", "Sympony", "Tarkelby", "Timbers", "Turen", "Umbodoben", "Waggletop", "Welber", "Wildwander"],
        extras=[],
    ),
    "draconato": RaceNamePool(
        label="draconato",
        male=["Adrex", "Arjhan", "Azzakh", "Balasar", "Baradad", "Bharash", "Bidreked", "Dadalan", "Dazzazn", "Direcris", "Donaar", "Fax", "Gargax", "Ghesh", "Gorbundus", "Greethen", "Heskan", "Hirrathak", "Ildrex", "Kaladan", "Kerkad", "Kiirith", "Kriv", "Maagog", "Medrash", "Mehen", "Mozikth", "Mreksh", "Mugrunden", "Nadarr", "Nithther", "Norkruuth", "Nykkan", "Pandjed", "Patrin", "Pijjirik", "Quarethon", "Rathkran", "Rhogar", "Rivaan", "Sethrekar", "Shamash", "Shedinn", "Srorthen", "Tarhun", "Torinn", "Trynnicus", "Valorean", "Vrondiss", "Zedaar"],
        female=["Akra", "Aasathra", "Antrara", "Arava", "Biri", "Blendaeth", "Burana", "Chassath", "Daar", "Dentratha", "Doudra", "Driindar", "Eggren", "Farideh", "Findex", "Furrele", "Gesrethe", "Gilkass", "Harann", "Havilar", "Hethress", "Hillanot", "Jaxi", "Jezean", "Jheri", "Kadana", "Kava", "Korinn", "Megren", "Mijira", "Mishann", "Nala", "Nuthra", "Perra", "Pogranix", "Pyxrin", "Quespa", "Raiann", "Rezena", "Ruloth", "Saphara", "Savaran", "Sora", "Surina", "Synthrin", "Tatyan", "Thava", "Uadjit", "Vezera", "Zykroff"],
        surnames=["Akambherylliax", "Argenthrixus", "Baharoosh", "Beryntolthropal", "Bhenkumbyrznaax", "Caavylteradyn", "Chumbyxirinnish", "Clethtinthiallor", "Daardendrian", "Delmirev", "Dhyrktelonis", "Ebynichtomonis", "Esstyrlynn", "Fharngnarthnost", "Ghaallixirn", "Grrrmmballhyst", "Gygazzylyshrift", "Hashphronyxadyn", "Hshhsstoroth", "Imbixtellrhyst", "Jerynomonis", "Jharthraxyn", "Kerrhylon", "Kimbatuul", "Lhamboldennish", "Linxakasendalor", "Mohradyllion", "Mystan", "Nemmonis", "Norixius", "Ophinshtalajiir", "Orexijandilin", "Pfaphnyrennish", "Phrahdrandon", "Pyraxtallinost", "Qyxpahrgh", "Raghthroknaar", "Shestendeliath", "Skaarzborroosh", "Sumnarghthrysh", "Tiammanthyllish", "Turnuroth", "Umbyrphrael", "Vangdondalor", "Verthisathurgiesh", "Wivvyrholdalphiax", "Wystongjiir", "Xephyrbahnor", "Yarjerit", "Zzzxaaxthroth"],
        extras=[],
    ),
    "tiefling": RaceNamePool(
        label="tiefling",
        male=["Abad", "Ahrim", "Akmen", "Amnon", "Andram", "Astar", "Balam", "Barakas", "Bathin", "Caim", "Chem", "Cimer", "Cressel", "Damakos", "Ekemon", "Euron", "Fenriz", "Forcas", "Habor", "Iados", "Kairon", "Leucis", "Mamnen", "Mantus", "Marbas", "Melech", "Merihim", "Modean", "Mordai", "Mormo", "Morthos", "Nicor", "Nirgel", "Oriax", "Paymon", "Pelaios", "Purson", "Qemuel", "Raam", "Rimmon", "Sammal", "Skamos", "Tethren", "Thamuz", "Therai", "Valafar", "Vassago", "Xappan", "Zepar", "Zephan"],
        female=["Akta", "Anakis", "Armara", "Astaro", "Aym", "Azza", "Beleth", "Bryseis", "Bune", "Criella", "Damaia", "Decarabia", "Ea", "Gadreel", "Gomory", "Hecat", "Ishte", "Jezebeth", "Kali", "Kallista", "Kasdeya", "Kerris", "Lavina", "Leraje", "Lilith", "Makaria", "Manea", "Markosian", "Mastema", "Naamah", "Nemeia", "Nija", "Orianna", "Osah", "Phelaia", "Prosperine", "Purah", "Pyra", "Rieta", "Ronobe", "Ronwe", "Seddit", "Seere", "Sekhmet", "Semyaza", "Shava", "Shax", "Sorath", "Uzza", "Vapula"],
        surnames=["Ambition", "Art", "Carrion", "Chant", "Creed", "Death", "Debauchery", "Despair", "Doom", "Doubt", "Dread", "Ecstasy", "Ennui", "Entropy", "Excellence", "Fear", "Glory", "Gluttony", "Grief", "Hate", "Hope", "Horror", "Ideal", "Ignominy", "Laughter", "Love", "Lust", "Mayhem", "Mockery", "Murder", "Muse", "Music", "Mystery", "Nowhere", "Open", "Pain", "Passion", "Poetry", "Quest", "Random", "Reverence", "Revulsion", "Sorrow", "Temerity", "Torment", "Tragedy", "Vice", "Virtue", "Weary", "Wit"],
        extras=[],
        format_style="tiefling",
    ),
    "orc": RaceNamePool(
        label="meio-orc",
        male=["Argran", "Braak", "Brug", "Cagak", "Dench", "Dorn", "Dren", "Druuk", "Feng", "Gell", "Gnarsh", "Grumbar", "Gubrash", "Hagren", "Henk", "Hogar", "Holg", "Imsh", "Karash", "Karg", "Keth", "Korag", "Krusk", "Lubash", "Megged", "Mhurren", "Morg", "Nil", "Nybarg", "Odorr", "Ohr", "Rendar", "Resh", "Ront", "Rrath", "Sark", "Scrag", "Sheggen", "Shump", "Tanglar", "Tarak", "Thar", "Thokk", "Trag", "Ugarth", "Varg", "Vilberg", "Yurk", "Zed"],
        female=["Arha", "Baggi", "Bendoo", "Bilga", "Brakka", "Creega", "Drenna", "Ekk", "Emen", "Engong", "Fistula", "Gaaki", "Gorga", "Grai", "Greeba", "Grigi", "Gynk", "Hrathy", "Huru", "Ilga", "Kabbarg", "Kansif", "Lagazi", "Lezre", "Murgen", "Murook", "Myev", "Nagrette", "Neega", "Nella", "Nogu", "Oolah", "Ootah", "Ovak", "Ownka", "Puyet", "Reeza", "Shautha", "Silgre", "Sutha", "Tagga", "Tawar", "Tomph", "Ubada", "Vanchu", "Vola", "Volen", "Vorka", "Yevelda", "Zagga"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "gith": RaceNamePool(
        label="gith",
        male=["Elirdain", "Gaath", "Ja'adoc", "Kar'i'nas", "Lykus", "Quith", "Ris'a'an", "Tropos", "Viran", "Xamados", "Dak", "Duurth", "Ferzth", "Greth", "Hurm", "Kalla", "Muurg", "Nurm", "Shrakk", "Xorm"],
        female=["Aaryl", "B'noor", "Fenelzi'ir", "Jen'lig", "Pah'zel", "Quorstyl", "Sirruth", "Vaira", "Yessune", "Zar'ryth", "Adaka", "Adeya", "Ella", "Ezhelya", "Immilzin", "Izera", "Janara", "Loraya", "Uweya", "Vithka"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "lizardfolk": RaceNamePool(
        label="povo-lagarto",
        male=["Achuak (green)", "Aryte (war)", "Baeshra (animal)", "Darastrix (dragon)", "Garurt (axe)", "Jhank (hammer)", "Kepesk (storm)", "Kethend (gem)", "Korth (danger)", "Kosj (small)", "Kothar (demon)", "Litrix (armor)", "Mirik (song)", "Throden (many)", "Thurkear (night)", "Usk (iron)", "Valignat (burn)", "Vargach (battle)", "Vutha (black)", "Vyth (steel)"],
        female=["Achuak (green)", "Aryte (war)", "Baeshra (animal)", "Darastrix (dragon)", "Garurt (axe)", "Jhank (hammer)", "Kepesk (storm)", "Kethend (gem)", "Korth (danger)", "Kosj (small)", "Kothar (demon)", "Litrix (armor)", "Mirik (song)", "Throden (many)", "Thurkear (night)", "Usk (iron)", "Valignat (burn)", "Vargach (battle)", "Vutha (black)", "Vyth (steel)"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "golias": RaceNamePool(
        label="golias",
        male=["Aukan", "Eglath", "Gae-Al", "Gauthak", "Ilikan", "Keothi", "Kuori", "Lo-Kag", "Manneo", "Maveith", "Nalla", "Orilo", "Paavu", "Pethani", "Thalai", "Thotham", "Uthal", "Vaunea", "Vimak"],
        female=["Aukan", "Eglath", "Gae-Al", "Gauthak", "Ilikan", "Keothi", "Kuori", "Lo-Kag", "Manneo", "Maveith", "Nalla", "Orilo", "Paavu", "Pethani", "Thalai", "Thotham", "Uthal", "Vaunea", "Vimak"],
        surnames=["Anakalathai", "Elanithino", "Gathakanathi", "Kalagiano", "Katho-Olavi", "Kolae-Gileana", "Ogolakanu", "Thuliaga", "Thunukalathi", "Vaimei-Laga"],
        extras=["Bearkiller", "Dawncaller", "Fearless", "Flintfinder", "Horncarver", "Keeneye", "Lonehunter", "Longleaper", "Rootsmasher", "Skywatcher", "Steadyhand", "Threadtwister", "Twice-Orphaned", "Twistedlimb", "Wordpainter"],
        format_style="goliath",
    ),
    "tabaxi": RaceNamePool(
        label="tabaxi",
        male=["Cloud on the Mountaintop (Cloud)", "Five Timber (Timber)", "Jade Shoe (Jade)", "Left-Handed Hummingbird (Bird)", "Seven Thundercloud (Thunder)", "Skirt of Snakes (Snake)", "Smoking Mirror (Smoke)", "Stalking Moon (Moon)", "Two Dry Cloaks (Cloak)", "Silent Rain on Stone (Rain)"],
        female=["Cloud on the Mountaintop (Cloud)", "Five Timber (Timber)", "Jade Shoe (Jade)", "Left-Handed Hummingbird (Bird)", "Seven Thundercloud (Thunder)", "Skirt of Snakes (Snake)", "Smoking Mirror (Smoke)", "Stalking Moon (Moon)", "Two Dry Cloaks (Cloak)", "Silent Rain on Stone (Rain)"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "aarakocra": RaceNamePool(
        label="aarakocra",
        male=["Aera", "Aial", "Aur", "Deekek", "Errk", "Heehk", "Ikki", "Kleeck", "Oorr", "Ouss", "Quaf", "Quierk", "Salleek", "Urreek", "Zeed"],
        female=["Aera", "Aial", "Aur", "Deekek", "Errk", "Heehk", "Ikki", "Kleeck", "Oorr", "Ouss", "Quaf", "Quierk", "Salleek", "Urreek", "Zeed"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "centauro": RaceNamePool(
        label="centauro",
        male=["Bonmod", "Boruvo", "Chodi", "Drozan", "Kozim", "Milosh", "Ninos", "Oleksi", "Orval", "Radovas", "Radom", "Rostis", "Svetyos", "Tomis", "Trijiro", "Volim", "Vlodim", "Yarog", "Aughus", "Dririos", "Ormasos", "Volien", "Eno", "Roth", "Skelor", "Stihl"],
        female=["Daiva", "Dunja", "Elnaya", "Galisnya", "Irinya", "Kotyali", "Lalya", "Litisia", "Madya", "Mira", "Nedja", "Nikya", "Ostani", "Pinya", "Rada", "Raisya", "Stasolya", "Tatna", "Zhendoya", "Zoria", "Honotia", "Kelitia", "Lileo", "Meloe", "Bido", "Daxa", "Saya", "Tesia"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "changeling": RaceNamePool(
        label="changeling",
        male=["Aunn", "Bin", "Cas", "Dox", "Fie", "Hars", "Jin", "Lam", "Mas", "Nix", "Ot", "Paik", "Ruz", "Sim", "Toox", "Vil", "Yug"],
        female=["Aunn", "Bin", "Cas", "Dox", "Fie", "Hars", "Jin", "Lam", "Mas", "Nix", "Ot", "Paik", "Ruz", "Sim", "Toox", "Vil", "Yug"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "goblin": RaceNamePool(
        label="goblin",
        male=["Azzinax", "Babolax", "Blixanix", "Crixizix", "Dazzaz", "Estrix", "Finizix", "Juzba", "Kaluzax", "Lyzaxa", "Mizzix", "Myznar", "Nixispix", "Paxizaz", "Ravixiz", "Stixil", "Sunnix", "Tozinox", "Uxivozi", "Vazozav", "Wexiny", "Zizzix"],
        female=["Azzinax", "Babolax", "Blixanix", "Crixizix", "Dazzaz", "Estrix", "Finizix", "Juzba", "Kaluzax", "Lyzaxa", "Mizzix", "Myznar", "Nixispix", "Paxizaz", "Ravixiz", "Stixil", "Sunnix", "Tozinox", "Uxivozi", "Vazozav", "Wexiny", "Zizzix"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "kalashtar": RaceNamePool(
        label="kalashtar",
        male=["Coratash", "Dalavash", "Dolishara", "Halakosh", "Khoratari", "Koratana", "Lanhareth", "Molavakri", "Nevitash", "Sorashana", "Torashtai", "Valakhad", "Vishara"],
        female=["Coratash", "Dalavash", "Dolishara", "Halakosh", "Khoratari", "Koratana", "Lanhareth", "Molavakri", "Nevitash", "Sorashana", "Torashtai", "Valakhad", "Vishara"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "kenku": RaceNamePool(
        label="kenku",
        male=["Smasher", "Clanger", "Slicer", "Basher", "Rat Scratch", "Whistler", "Mouser", "Growler", "Sail Snap", "Hammerer", "Cutter", "Chimes", "Rustle", "Drop-Clink"],
        female=["Smasher", "Clanger", "Slicer", "Basher", "Rat Scratch", "Whistler", "Mouser", "Growler", "Sail Snap", "Hammerer", "Cutter", "Chimes", "Rustle", "Drop-Clink"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "leonino": RaceNamePool(
        label="leonino",
        male=["Apto", "Athoz", "Baragon", "Bryguz", "Eremoz", "Gorioz", "Grexes", "Oriz", "Pyxathor", "Teoz", "Xemnon", "Xior"],
        female=["Aletha", "Atagone", "Demne", "Doxia", "Ecate", "Eriz", "Gragonde", "Iadma", "Koila", "Oramne", "Seza", "Ziore"],
        surnames=["of the Embereye", "of the Flintclaw", "of the Goldenfield", "of the Ironmane", "of the Starfeller", "of the Sunguides"],
        extras=[],
    ),
    "loxodonte": RaceNamePool(
        label="loxodonte",
        male=["Bayul", "Berov", "Brooj", "Chedumov", "Dobrun", "Droozh", "Golomov", "Heruj", "Ilromov", "Kel", "Nikoom", "Ondros", "Radomov", "Svetel", "Tamuj", "Throom", "Vasool"],
        female=["Ajj", "Boja", "Dancu", "Dooja", "Elyuja", "Fanoor", "Irij", "Jasoo", "Katrun", "Lyooda", "Mayja", "Radu", "Shuja", "Soofya", "Totoor", "Verij", "Vesmova", "Yoolna", "Zarij", "Zoorja"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "minotauro": RaceNamePool(
        label="minotauro",
        male=["Bamvros", "Fotiyinos", "Halafotios", "Keranios", "Menetavro", "Nikavros", "Prodos", "Rhordon", "Tavrostenes", "Thyrogog"],
        female=["Bozzri", "Dhazdoro", "Erinimachis", "Ghalantzo", "Halafoti", "Kerania", "Mitavra", "Philoprodis", "Tavromiki", "Ypoudoris"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "satiro": RaceNamePool(
        label="sátiro",
        male=["Alekos", "Dimi", "Filippos", "Ilias", "Kyriakos", "Neofytos", "Omiros", "Pantelis", "Spyro", "Takis", "Zenon"],
        female=["Aliki", "Avra", "Chara", "Dafni", "Eirini", "Elpida", "Irini", "Kaiti", "Lia", "Niki", "Tasia", "Xeni", "Yanna", "Zoi"],
        surnames=["Bounder", "Bristlechin", "Clip-Clop", "Dappleback", "Hopper", "Nobblehorn", "Orangebeard", "Quickfoot", "Scrufflebutt", "Sunbeam", "Skiphoof", "Twinkle-Eyes"],
        extras=[],
    ),
    "tortle": RaceNamePool(
        label="tortle",
        male=["Baka", "Damu", "Gar", "Gura", "Ini", "Jappa", "Kinlek", "Krull", "Lim", "Lop", "Nortle", "Nulka", "Olo", "Ploqwat", "Quee", "Queg", "Quott", "Sunny", "Tibor", "Ubo", "Uhok", "Wabu", "Xelbuk", "Xopa", "Yog"],
        female=["Baka", "Damu", "Gar", "Gura", "Ini", "Jappa", "Kinlek", "Krull", "Lim", "Lop", "Nortle", "Nulka", "Olo", "Ploqwat", "Quee", "Queg", "Quott", "Sunny", "Tibor", "Ubo", "Uhok", "Wabu", "Xelbuk", "Xopa", "Yog"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "tritao": RaceNamePool(
        label="tritão",
        male=["Bysseus", "Cetos", "Galaukus", "Galiton", "Kenessos", "Odexes", "Palamon", "Pontreus", "Rheteus", "Thrasios", "Corus", "Delnis", "Jhimas", "Keros", "Molos", "Nalos", "Vodos", "Zunis"],
        female=["Amathe", "Gnorcys", "Leurybia", "Margomestra", "Nereones", "Oleia", "Samathe", "Saphiro", "Tethene", "Theaneia", "Thectra", "Aryn", "Belthyn", "Duthyn", "Feloren", "Otanyn", "Shalryn", "Vlaryn", "Wolyn"],
        surnames=["Ahlorsath", "Pumanath", "Vuuvaxath"],
        extras=[],
    ),
    "warforged": RaceNamePool(
        label="forjado bélico",
        male=["Anchor", "Banner", "Bastion", "Blade", "Blue", "Bow", "Cart", "Church", "Crunch", "Crystal", "Dagger", "Dent", "Five", "Glaive", "Hammer", "Iron", "Lucky", "Mace", "Oak", "Onyx", "Pierce", "Red", "Rod", "Rusty", "Scout", "Seven", "Shield", "Slash", "Smith", "Spike", "Temple", "Vault", "Wall"],
        female=["Anchor", "Banner", "Bastion", "Blade", "Blue", "Bow", "Cart", "Church", "Crunch", "Crystal", "Dagger", "Dent", "Five", "Glaive", "Hammer", "Iron", "Lucky", "Mace", "Oak", "Onyx", "Pierce", "Red", "Rod", "Rusty", "Scout", "Seven", "Shield", "Slash", "Smith", "Spike", "Temple", "Vault", "Wall"],
        surnames=[],
        extras=[],
        format_style="single",
    ),
    "cidade": RaceNamePool(
        label="local",
        male=["Forte", "Vila", "Porto", "Cidadela", "Vale", "Pico", "Ponte", "Refúgio", "Bastilha", "Ruínas"],
        female=["Forte", "Vila", "Porto", "Cidadela", "Vale", "Pico", "Ponte", "Refúgio", "Bastilha", "Ruínas"],
        surnames=["de Ferro", "das Cinzas", "da Alvorada", "do Corvo", "de Pedra-Negra", "do Rio Prateado", "da Neblina", "dos Ventos", "do Dragão Adormecido", "da Forja Antiga"],
        extras=[],
    ),
    "npc": RaceNamePool(
        label="NPC",
        male=["Aseir", "Bardeid", "Haseid", "Khemed", "Mehmen", "Sudeiman", "Zasheir", "Darvin", "Dorn", "Evendur", "Gorstag", "Grim", "Helm", "Malark", "Morn", "Randal", "Stedd", "Bor", "Fodel", "Glar", "Grigor", "Igan", "Ivor", "Kosef", "Mival", "Orel", "Pavel", "Sergor", "Ander", "Blath", "Bran", "Frath", "Geth", "Lander", "Luth", "Malcer", "Stor", "Taman", "Urth"],
        female=["Atala", "Ceidil", "Hama", "Jasmal", "Meilil", "Seipora", "Yasheira", "Zasheida", "Arveene", "Esvele", "Jhessail", "Kerri", "Lureene", "Miri", "Rowan", "Shandri", "Tessele", "Alethra", "Kara", "Katernin", "Mara", "Natali", "Olma", "Tana", "Zora", "Amafrey", "Betha", "Cefrey", "Kethra", "Marnia", "Olga", "Silifrey", "Westra"],
        surnames=["Basha", "Dumein", "Jassan", "Khalid", "Mostana", "Pashar", "Rein", "Amblecrown", "Buckman", "Dundragon", "Evenwood", "Greycastle", "Tallstag", "Bersk", "Chernin", "Dotsk", "Kulenov", "Marsk", "Nemetsk", "Shemov", "Starag", "Brightwood", "Helder", "Hornraven", "Lackman", "Stormwind", "Windrivver"],
        extras=[],
    ),
}

CATEGORY_ALIASES: Dict[str, str] = {
    "taverna": "taverna",
    "taberna": "taverna",
    "estalagem": "taverna",
    "anao": "anao",
    "ana": "anao",
    "dwarf": "anao",
    "elfo": "elfo",
    "elfa": "elfo",
    "elf": "elfo",
    "orc": "orc",
    "meio-orc": "orc",
    "half-orc": "orc",
    "goblin": "goblin",
    "halfling": "halfling",
    "hobbit": "halfling",
    "gnomo": "gnomo",
    "gnoma": "gnomo",
    "gnome": "gnomo",
    "draconato": "draconato",
    "draconata": "draconato",
    "dragonborn": "draconato",
    "tiefling": "tiefling",
    "gith": "gith",
    "githyanki": "gith",
    "githzerai": "gith",
    "lizardfolk": "lizardfolk",
    "povo-lagarto": "lizardfolk",
    "homem-lagarto": "lizardfolk",
    "golias": "golias",
    "goliath": "golias",
    "tabaxi": "tabaxi",
    "aarakocra": "aarakocra",
    "centauro": "centauro",
    "centaura": "centauro",
    "centaur": "centauro",
    "changeling": "changeling",
    "metamorfo": "changeling",
    "kalashtar": "kalashtar",
    "kenku": "kenku",
    "leonino": "leonino",
    "leonina": "leonino",
    "leonin": "leonino",
    "loxodonte": "loxodonte",
    "loxodon": "loxodonte",
    "minotauro": "minotauro",
    "minotaura": "minotauro",
    "minotaur": "minotauro",
    "satiro": "satiro",
    "satyr": "satiro",
    "tortle": "tortle",
    "tritao": "tritao",
    "triton": "tritao",
    "warforged": "warforged",
    "forjado belico": "warforged",
    "cidade": "cidade",
    "vila": "cidade",
    "reino": "cidade",
    "masmorra": "cidade",
    "npc": "npc",
    "personagem": "npc",
    "humano": "npc",
    "humana": "npc",
    "human": "npc",
    "aventureiro": "npc",
    "mago": "npc",
    "guerreiro": "npc",
    "ladino": "npc",
    "bardo": "npc",
    "clerigo": "npc",
    "paladino": "npc",
}

FEMININE_CATEGORY_TERMS = {"ana", "elfa", "gnoma", "draconata", "centaura", "leonina", "minotaura", "humana"}

PLURAL_CATEGORY_MAP = {
    "anoes": "anao",
    "dwarves": "dwarf",
    "tritoes": "tritao",
    "personagens": "personagem",
    "estalagens": "estalagem",
    "forjados belicos": "forjado belico",
}

FIVETOOLS_RACE_KEY_MAP = {
    "Dragonborn": "draconato",
    "Dwarf": "anao",
    "Elf": "elfo",
    "Gith": "gith",
    "Gnome": "gnomo",
    "Half-Orc": "orc",
    "Halfling": "halfling",
    "Human": "npc",
    "Lizardfolk": "lizardfolk",
    "Tiefling": "tiefling",
}

_fivetools_names_loaded = False


def merge_unique(target: List[str], values: List[str]) -> None:
    existing = set(target)
    for val in values:
        if val and val not in existing:
            target.append(val)
            existing.add(val)


def apply_5etools_names_payload(payload: dict) -> int:
    added = 0
    for entry in payload.get("name") or []:
        if not isinstance(entry, dict):
            continue
        pool_key = FIVETOOLS_RACE_KEY_MAP.get(str(entry.get("name", "")))
        if not pool_key or pool_key not in RACE_NAME_POOLS:
            continue
        pool = RACE_NAME_POOLS[pool_key]
        for table in entry.get("tables") or []:
            if not isinstance(table, dict):
                continue
            option = str(table.get("option", "")).lower()
            rows = [str(r.get("result", "")).strip() for r in (table.get("table") or []) if isinstance(r, dict) and r.get("result")]
            if not rows:
                continue
            before = len(pool.male) + len(pool.female) + len(pool.surnames)
            if "female" in option:
                merge_unique(pool.female, rows)
            elif "male" in option or "general" in option:
                merge_unique(pool.male, rows)
                if "general" in option:
                    merge_unique(pool.female, rows)
            elif "clan" in option or "family" in option or "virtue" in option:
                merge_unique(pool.surnames, rows)
            added += (len(pool.male) + len(pool.female) + len(pool.surnames)) - before
    return added


def ensure_5etools_names_loaded() -> None:
    global _fivetools_names_loaded
    if _fivetools_names_loaded:
        return
    _fivetools_names_loaded = True
    if os.getenv("ENABLE_FIVETOOLS_REMOTE_NAMES", "true").strip().lower() not in ("true", "1", "yes"):
        return
    for url in FIVETOOLS_NAMES_URLS:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as response:
                if response.status == 200:
                    payload = json.loads(response.read().decode("utf-8"))
                    apply_5etools_names_payload(payload)
                    return
        except Exception:
            continue


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


@dataclass(frozen=True)
class DiceRollSpec:
    count: int = 1
    sides: int = 20
    modifier: int = 0
    mode: Optional[str] = None
    keep: Optional[int] = None


def parse_number_token(token: Optional[str], default: int) -> int:
    if not token:
        return default
    cleaned = token.strip().lower()
    if cleaned in WORD_NUMBERS:
        return WORD_NUMBERS[cleaned]
    return int(cleaned) if cleaned.isdigit() else default


def build_dice_roll_spec(
    raw_count: Optional[str],
    raw_sides: Optional[str],
    mod_sign: Optional[str] = None,
    mod_val: Optional[str] = None,
    keep_mode: Optional[str] = None,
    keep_val: Optional[str] = None,
    adv_word: Optional[str] = None,
    drop_lowest: bool = False,
) -> Optional[DiceRollSpec]:
    sides = parse_number_token(raw_sides, 0)
    if sides < 1:
        return None
    sides = min(sides, MAX_DICE_SIDES)
    count = max(1, min(parse_number_token(raw_count, 1), MAX_DICE_COUNT))
    modifier = 0
    if mod_sign and mod_val and mod_val.isdigit():
        sign = -1 if mod_sign.strip().lower() in ("-", "menos") else 1
        modifier = sign * min(int(mod_val), MAX_DICE_MODIFIER)

    mode: Optional[str] = None
    keep: Optional[int] = None

    if adv_word:
        adv_clean = adv_word.strip().lower()
        mode = "disadvantage" if adv_clean == "desvantagem" else "advantage"
        count = 2
        keep = 1
    elif keep_mode and keep_val and keep_val.isdigit():
        parsed_keep = max(1, min(int(keep_val), count))
        if count == 2 and parsed_keep == 1 and sides == 20:
            mode = "advantage" if keep_mode.lower() == "kh" else "disadvantage"
            keep = 1
        else:
            mode = "keep_highest" if keep_mode.lower() == "kh" else "keep_lowest"
            keep = parsed_keep
    elif drop_lowest and count >= 2:
        mode = "keep_highest"
        keep = count - 1

    return DiceRollSpec(count=count, sides=sides, modifier=modifier, mode=mode, keep=keep)


def is_pure_dice_notation(question: str) -> bool:
    normalized = strip_accents(question.strip().lower())
    return bool(normalized) and DIRECT_DICE_NOTATION_PATTERN.match(normalized) is not None


def _resolve_fuzzy_name_category(text: str) -> Tuple[Optional[str], Optional[str]]:
    colloquial = normalize_colloquial_pt(text)
    tokens = [tok for tok in re.findall(r"[a-z]+", colloquial) if len(tok) >= 3]
    gender: Optional[str] = None
    for tok in tokens:
        if tok.startswith(("masc", "homem")):
            gender = "male"
        elif tok.startswith(("fem", "mulher")):
            gender = "female"
        elif tok in ("virtude", "cla"):
            gender = tok
    for tok in tokens:
        singular = PLURAL_CATEGORY_MAP.get(tok, tok[:-1] if tok.endswith("s") and tok[:-1] in CATEGORY_ALIASES else tok)
        if singular in CATEGORY_ALIASES:
            if not gender and singular in FEMININE_CATEGORY_TERMS:
                gender = "female"
            return singular, gender
    best_alias: Optional[str] = None
    best_score = 0.0
    name_stop = {
        "nome", "nomes", "gera", "gerar", "cria", "criar", "ideia", "ideias", "sugere", "sugestao",
        "para", "quero", "preciso", "manda", "fala", "diz", "ignis", "mestre", "forja", "legal",
        "bom", "boa", "brabo", "maneiro", "aleatorio", "masculino", "feminino",
    }
    for tok in tokens:
        if tok in name_stop or len(tok) < 4:
            continue
        tok_phon = phonetic_key(tok)
        for alias in CATEGORY_ALIASES:
            if " " in alias:
                continue
            if tok_phon and tok_phon == phonetic_key(alias):
                score = 0.95
            else:
                score = string_similarity(tok, alias)
            if score >= 0.78 and score > best_score:
                best_score = score
                best_alias = alias
    if best_alias:
        if not gender and best_alias in FEMININE_CATEGORY_TERMS:
            gender = "female"
        return best_alias, gender
    if any(tok in {"nome", "nomes"} for tok in tokens):
        return "npc", gender
    return None, gender


def parse_dice_roll_request(question: str) -> Optional[DiceRollSpec]:
    normalized = strip_accents(question.strip().lower())
    if not normalized:
        return None

    colloquial = normalize_colloquial_pt(question)
    for candidate in (normalized, colloquial):
        if ATTRIBUTE_ROLL_PATTERN.match(candidate):
            return DiceRollSpec(count=4, sides=6, modifier=0, mode="attributes", keep=3)
        if ROLL_COMMAND_VERB_PATTERN.search(candidate) and re.search(r"\batributos?\b", candidate) and not DICE_INTERROGATIVE_GUARD_PATTERN.search(candidate):
            return DiceRollSpec(count=4, sides=6, modifier=0, mode="attributes", keep=3)

        direct_match = DIRECT_DICE_NOTATION_PATTERN.match(candidate)
        if direct_match:
            return build_dice_roll_spec(
                direct_match.group("count"),
                direct_match.group("sides"),
                direct_match.group("mod_sign"),
                direct_match.group("mod_val"),
                keep_mode=direct_match.group("keep_mode"),
                keep_val=direct_match.group("keep_val"),
                adv_word=direct_match.group("adv"),
            )

        if DICE_INTERROGATIVE_GUARD_PATTERN.search(candidate):
            continue

        if not ROLL_COMMAND_VERB_PATTERN.search(candidate):
            continue

        adv_match = ADVANTAGE_WORD_PATTERN.search(candidate)
        adv_word = adv_match.group("adv") if adv_match else None
        drop_lowest = DROP_LOWEST_PATTERN.search(candidate) is not None

        inline_match = INLINE_DICE_NOTATION_PATTERN.search(candidate)
        if inline_match:
            raw_count = inline_match.group("count") or inline_match.group("word_count")
            return build_dice_roll_spec(
                raw_count,
                inline_match.group("sides"),
                inline_match.group("mod_sign"),
                inline_match.group("mod_val"),
                keep_mode=inline_match.group("keep_mode"),
                keep_val=inline_match.group("keep_val"),
                adv_word=adv_word,
                drop_lowest=drop_lowest,
            )

        natural_match = NATURAL_DICE_SIDES_PATTERN.search(candidate)
        if natural_match:
            return build_dice_roll_spec(
                natural_match.group("count"),
                natural_match.group("sides"),
                natural_match.group("mod_sign"),
                natural_match.group("mod_val"),
                adv_word=adv_word,
                drop_lowest=drop_lowest,
            )

        range_match = NATURAL_RANGE_ROLL_PATTERN.search(candidate)
        if range_match:
            return build_dice_roll_spec("1", range_match.group("sides"))

        if GENERIC_DICE_REQUEST_PATTERN.search(candidate):
            return build_dice_roll_spec("1", "20", adv_word=adv_word)

    return None


def roll_die(sides: int) -> int:
    return secrets.randbelow(sides) + 1


def format_dice_modifier(modifier: int, spaced: bool = False) -> str:
    if modifier == 0:
        return ""
    sign = "+" if modifier > 0 else "-"
    value = abs(modifier)
    return f" {sign} {value}" if spaced else f"{sign}{value}"


def build_dice_roll_response(spec: DiceRollSpec, rolls: Optional[List[int]] = None) -> AskIgnisResponse:
    if spec.mode == "attributes":
        if rolls is not None and len(rolls) == 6:
            totals = list(rolls)
        else:
            totals = []
            for _ in range(6):
                four_dice = sorted((roll_die(6) for _ in range(4)), reverse=True)
                totals.append(sum(four_dice[:3]))
        values_str = ", ".join(str(v) for v in totals)
        answer = f"Resultado dos atributos (4d6): {values_str}"
        return AskIgnisResponse(
            answer=answer,
            expression="confident",
            segments=[SpeechSegment(expression="confident", text=answer)],
            source_documents=[],
        )

    actual_rolls = list(rolls) if rolls is not None else [roll_die(spec.sides) for _ in range(spec.count)]
    mod_compact = format_dice_modifier(spec.modifier, spaced=False)
    mod_spaced = format_dice_modifier(spec.modifier, spaced=True)

    if spec.mode in ("advantage", "disadvantage"):
        chosen = max(actual_rolls) if spec.mode == "advantage" else min(actual_rolls)
        total = chosen + spec.modifier
        mode_label = "vantagem" if spec.mode == "advantage" else "desvantagem"
        rolls_text = ", ".join(str(value) for value in actual_rolls)
        answer = f"Resultado do d{spec.sides}{mod_compact} ({mode_label}): {total} ({rolls_text}{mod_spaced})"
        primary_roll = chosen
        is_single_outcome = True
    elif spec.mode in ("keep_highest", "keep_lowest") and spec.keep:
        ordered = sorted(actual_rolls, reverse=(spec.mode == "keep_highest"))
        kept = ordered[: spec.keep]
        total = sum(kept) + spec.modifier
        kind = "maiores" if spec.mode == "keep_highest" else "menores"
        rolls_text = ", ".join(str(value) for value in actual_rolls)
        answer = f"Resultado de {spec.count}d{spec.sides}{mod_compact} ({spec.keep} {kind}): {total} ({rolls_text}{mod_spaced})"
        primary_roll = total
        is_single_outcome = False
    else:
        total = sum(actual_rolls) + spec.modifier
        if spec.count == 1:
            label = f"do d{spec.sides}{mod_compact}"
            breakdown = f" ({actual_rolls[0]}{mod_spaced})" if spec.modifier != 0 else ""
            primary_roll = actual_rolls[0]
            is_single_outcome = True
        else:
            label = f"de {spec.count}d{spec.sides}{mod_compact}"
            rolls_text = ", ".join(str(value) for value in actual_rolls)
            breakdown = f" ({rolls_text}{mod_spaced})"
            primary_roll = total
            is_single_outcome = False
        answer = f"Resultado {label}: {total}{breakdown}"

    if is_single_outcome and spec.sides >= 4 and primary_roll == spec.sides:
        expression: IgnisExpression = "surprised"
    elif is_single_outcome and spec.sides >= 4 and primary_roll == 1:
        expression = "laughing"
    else:
        expression = "confident"

    return AskIgnisResponse(
        answer=answer,
        expression=expression,
        segments=[SpeechSegment(expression=expression, text=answer)],
        source_documents=[],
    )


def build_coin_flip_response(forced_side: Optional[str] = None) -> AskIgnisResponse:
    side = forced_side or secrets.choice(("Cara", "Coroa"))
    answer = f"Resultado da moeda: {side}"
    return AskIgnisResponse(
        answer=answer,
        expression="wink",
        segments=[SpeechSegment(expression="wink", text=answer)],
        source_documents=[],
    )


def split_candidate_items(raw_items: str) -> List[str]:
    cleaned = raw_items.strip(" ?!.,;:-")
    parts = re.split(r"\s*(?:,|;|\be\b|\bou\b)\s*", cleaned, flags=re.IGNORECASE)
    items = [part.strip(" ?!.,;:-'\"") for part in parts if part.strip(" ?!.,;:-'\"")]
    return items[:30]


def build_turn_order_response(items: List[str]) -> AskIgnisResponse:
    shuffled = list(items)
    secrets.SystemRandom().shuffle(shuffled)
    formatted = ", ".join(f"{idx}º {item}" for idx, item in enumerate(shuffled, start=1))
    answer = f"Resultado da ordem: {formatted}"
    return AskIgnisResponse(
        answer=answer,
        expression="confident",
        segments=[SpeechSegment(expression="confident", text=answer)],
        source_documents=[],
    )


def build_pick_option_response(items: List[str], chosen: Optional[str] = None) -> AskIgnisResponse:
    winner = chosen or secrets.choice(items)
    answer = f"Resultado do sorteio: {winner}"
    return AskIgnisResponse(
        answer=answer,
        expression="confident",
        segments=[SpeechSegment(expression="confident", text=answer)],
        source_documents=[],
    )


def build_generated_name_response(raw_category: str, gender: Optional[str] = None) -> AskIgnisResponse:
    ensure_5etools_names_loaded()
    cleaned_cat = re.sub(r"\s+", " ", strip_accents(raw_category.strip().lower()))
    cleaned_cat = PLURAL_CATEGORY_MAP.get(cleaned_cat, cleaned_cat)
    if cleaned_cat not in CATEGORY_ALIASES and cleaned_cat.endswith("s") and cleaned_cat[:-1] in CATEGORY_ALIASES:
        cleaned_cat = cleaned_cat[:-1]
    key = CATEGORY_ALIASES.get(cleaned_cat, "npc")
    if key == "taverna":
        name = f"{secrets.choice(TAVERN_PREFIXES)} {secrets.choice(TAVERN_SUFFIXES)}"
        answer = f"Resultado (nome de taverna): {name}"
    else:
        pool = RACE_NAME_POOLS[key]
        effective_gender = (gender or "").strip().lower()
        if not effective_gender and cleaned_cat in FEMININE_CATEGORY_TERMS:
            effective_gender = "female"
        elif effective_gender.startswith("fem"):
            effective_gender = "female"
        elif effective_gender.startswith("masc"):
            effective_gender = "male"

        if effective_gender == "female" and pool.female:
            first_candidates = pool.female
        elif effective_gender == "male" and pool.male:
            first_candidates = pool.male
        else:
            first_candidates = (pool.male + pool.female) or pool.male

        first_name = secrets.choice(first_candidates)
        if pool.format_style == "single":
            name = first_name
        elif pool.format_style == "goliath":
            nickname = secrets.choice(pool.extras) if pool.extras else ""
            clan = secrets.choice(pool.surnames) if pool.surnames else ""
            name = f'{first_name} "{nickname}" {clan}'.strip()
        elif pool.format_style == "tiefling":
            if effective_gender == "virtude" and pool.surnames:
                name = secrets.choice(pool.surnames)
            elif pool.surnames:
                virtue = secrets.choice(pool.surnames)
                name = f"{first_name} ({virtue})"
            else:
                name = first_name
        else:
            if pool.surnames:
                name = f"{first_name} {secrets.choice(pool.surnames)}"
            else:
                name = first_name
        answer = f"Resultado (nome de {pool.label}): {name}"
    return AskIgnisResponse(
        answer=answer,
        expression="wink",
        segments=[SpeechSegment(expression="wink", text=answer)],
        source_documents=[],
    )


def execute_routed_tool(intent: str, tool_args: Optional[dict], question: str) -> Optional[AskIgnisResponse]:
    args = tool_args if isinstance(tool_args, dict) else {}
    if intent == "tool_coin":
        return build_coin_flip_response()
    if intent == "tool_dice":
        parsed = parse_dice_roll_request(question)
        if parsed is not None:
            return build_dice_roll_response(parsed)
        mode = str(args.get("mode") or "").strip().lower() or None
        if mode == "attributes":
            return build_dice_roll_response(DiceRollSpec(count=4, sides=6, modifier=0, mode="attributes", keep=3))
        sides = int(args["sides"]) if str(args.get("sides", "")).isdigit() else 20
        count = int(args["count"]) if str(args.get("count", "")).isdigit() else (2 if mode in ("advantage", "disadvantage") else 1)
        raw_mod = args.get("modifier", 0)
        try:
            modifier = int(raw_mod)
        except (TypeError, ValueError):
            modifier = 0
        keep = int(args["keep"]) if str(args.get("keep", "")).isdigit() else (1 if mode in ("advantage", "disadvantage") else None)
        spec = DiceRollSpec(
            count=max(1, min(count, MAX_DICE_COUNT)),
            sides=max(2, min(sides, MAX_DICE_SIDES)),
            modifier=max(-MAX_DICE_MODIFIER, min(modifier, MAX_DICE_MODIFIER)),
            mode=mode if mode in ("advantage", "disadvantage", "keep_highest", "keep_lowest", "attributes") else None,
            keep=keep,
        )
        return build_dice_roll_response(spec)
    if intent in ("tool_turn_order", "tool_pick_option"):
        raw_items = args.get("items")
        if isinstance(raw_items, list):
            items = [str(item).strip() for item in raw_items if str(item).strip()][:30]
        elif isinstance(raw_items, str) and raw_items.strip():
            items = split_candidate_items(raw_items)
        else:
            items = _extract_freeform_list_items(question)
        if len(items) >= 2:
            return build_turn_order_response(items) if intent == "tool_turn_order" else build_pick_option_response(items)
        return None
    if intent == "tool_name":
        category = str(args.get("category") or "").strip()
        gender = str(args.get("gender") or "").strip() or None
        if category:
            resolved_cat, resolved_gender = _resolve_fuzzy_name_category(category)
            return build_generated_name_response(resolved_cat or category, gender=gender or resolved_gender)
        fallback_cat, fallback_gender = _resolve_fuzzy_name_category(question)
        if fallback_cat:
            return build_generated_name_response(fallback_cat, gender=gender or fallback_gender)
    return None


def _extract_freeform_list_items(question: str) -> List[str]:
    colon_split = re.split(r"[:\-]", question, maxsplit=1)
    if len(colon_split) == 2:
        items = split_candidate_items(colon_split[1])
        if len(items) >= 2:
            return items
    cue_match = re.search(
        r"\b(?:entre|dentre|jogadores|ordem|iniciativa|primeiro|comeca|escolhe|sorteia|embaralha)\b(?:\s+(?:a|o|os|as|de|dos|das|para|pra|ai|mim|nois|nos))*\s+(.+)$",
        question.strip(),
        flags=re.IGNORECASE,
    )
    if cue_match:
        tail = re.sub(r"\s+(?:por\s+favor|pfv|pfvr|ai|agora|ignis|mestre)[?!.]*$", "", cue_match.group(1), flags=re.IGNORECASE)
        items = split_candidate_items(tail)
        if len(items) >= 2:
            return items
    return []


def resolve_tabletop_tool_response(question: str) -> Optional[AskIgnisResponse]:
    dice_roll = parse_dice_roll_request(question)
    if dice_roll is not None:
        return build_dice_roll_response(dice_roll)

    normalized = strip_accents(question.strip().lower())
    if not normalized:
        return None
    colloquial = normalize_colloquial_pt(question)

    for candidate in (normalized, colloquial):
        if COIN_FLIP_PATTERN.match(candidate):
            return build_coin_flip_response()
    if re.search(r"\b(?:cara\s+(?:ou|o)\s+coroa|(?:joga|lanca|gira|tira|sorteia|rola)\s+(?:uma\s+|a\s+|na\s+)?moeda)\b", colloquial):
        if not DICE_INTERROGATIVE_GUARD_PATTERN.search(colloquial):
            return build_coin_flip_response()

    if not EXPLICIT_PLATFORM_GUARD_PATTERN.search(colloquial):
        order_match = TURN_ORDER_PATTERN.match(question.strip())
        if order_match and strip_accents(order_match.group(0).lower()):
            items = split_candidate_items(order_match.group("items"))
            if len(items) >= 2:
                return build_turn_order_response(items)
        if re.search(r"\b(?:ordem\s+(?:de\s+)?(?:turno|iniciativa|jogadores|mesa)|embaralha(?:r)?|define\s+(?:a\s+)?iniciativa)\b", colloquial):
            items = _extract_freeform_list_items(question)
            if len(items) >= 2:
                return build_turn_order_response(items)

        pick_match = PICK_OPTION_PATTERN.match(question.strip())
        if pick_match:
            items = split_candidate_items(pick_match.group("items"))
            if len(items) >= 2:
                return build_pick_option_response(items)
        if re.search(r"\b(?:quem\s+(?:comeca|vai\s+primeiro|joga\s+primeiro)|(?:escolhe|sorteia|decide)\s+(?:um|uma|alguem|quem|qual))\b", colloquial):
            items = _extract_freeform_list_items(question)
            if len(items) >= 2:
                return build_pick_option_response(items)

        for candidate in (normalized, colloquial):
            name_match = NAME_GENERATOR_PATTERN.match(candidate)
            if name_match:
                gender = name_match.group("pre_gender") or name_match.group("post_gender")
                return build_generated_name_response(name_match.group("category"), gender=gender)

        if re.search(r"\bnomes?\b", colloquial) and re.search(
            r"\b(?:gera|gerar|cria|criar|inventa|sugere|sugestao|ideia|ideias|sorteia|manda|da|dar|quero|queria|preciso)\b",
            colloquial,
        ):
            if not re.search(r"\b(?:qual\s+seu\s+nome|como\s+mudo\s+meu\s+nome|trocar\s+nome)\b", colloquial):
                fuzzy_cat, fuzzy_gender = _resolve_fuzzy_name_category(question)
                if fuzzy_cat:
                    return build_generated_name_response(fuzzy_cat, gender=fuzzy_gender)

    return None


EXPLICIT_PLATFORM_GUARD_PATTERN = re.compile(
    r"\b(?:tableforge|table\s*forge|plataforma|aplicativo|app|painel|site|ficha\s+no\s+app)\b",
    re.IGNORECASE,
)
