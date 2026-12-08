from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata
import zlib

import numpy as np

logger = logging.getLogger("ignis.semantic_nlp")

SLANG_TOKEN_MAP: Dict[str, str] = {
    "vc": "voce",
    "vcs": "voces",
    "voceis": "voces",
    "ce": "voce",
    "oce": "voce",
    "tu": "voce",
    "q": "que",
    "qe": "que",
    "oq": "o que",
    "oqe": "o que",
    "pq": "porque",
    "porq": "porque",
    "pfv": "por favor",
    "pfvr": "por favor",
    "pls": "por favor",
    "plz": "por favor",
    "blz": "beleza",
    "bele": "beleza",
    "td": "tudo",
    "tdo": "tudo",
    "bao": "bom",
    "bon": "bom",
    "ctg": "com voce",
    "cmg": "comigo",
    "tb": "tambem",
    "tbm": "tambem",
    "tmb": "tambem",
    "eh": "e",
    "num": "nao",
    "naum": "nao",
    "nn": "nao",
    "pa": "para",
    "pra": "para",
    "pro": "para o",
    "pros": "para os",
    "pras": "para as",
    "qndo": "quando",
    "qdo": "quando",
    "qd": "quando",
    "qnt": "quanto",
    "qnts": "quantos",
    "qntas": "quantas",
    "qm": "quem",
    "cm": "como",
    "cmo": "como",
    "aonde": "onde",
    "ond": "onde",
    "nd": "nada",
    "obg": "obrigado",
    "obgd": "obrigado",
    "brigadao": "obrigado",
    "brigado": "obrigado",
    "brigada": "obrigada",
    "vlw": "valeu",
    "flw": "falou",
    "slv": "salve",
    "funfa": "funciona",
    "funcina": "funciona",
    "fuciona": "funciona",
    "upando": "subir",
    "upar": "subir",
    "upa": "subir",
    "boneco": "personagem",
    "char": "personagem",
    "perssonagem": "personagem",
    "personagen": "personagem",
    "fixa": "ficha",
    "tabulero": "tabuleiro",
    "boargame": "boardgame",
    "boardigame": "boardgame",
    "campania": "campanha",
    "canpanha": "campanha",
    "config": "configuracoes",
    "configs": "configuracoes",
    "cel": "aplicativo",
    "celular": "aplicativo",
    "zap": "mensagem",
    "moedinha": "moeda",
    "1o": "primeiro",
    "1a": "primeira",
}

MIM_VERB_FOLLOWERS = {
    "ajuda",
    "ajudar",
    "da",
    "dar",
    "fala",
    "falar",
    "diz",
    "diga",
    "explica",
    "explicar",
    "passa",
    "passar",
    "mostra",
    "mostrar",
    "manda",
    "mandar",
    "gera",
    "gerar",
    "cria",
    "criar",
    "rola",
    "rolar",
    "sorteia",
    "sortear",
    "ensina",
    "ensinar",
}

DE_PREPOSITION_FOLLOWERS = {
    "anao",
    "anoes",
    "elfo",
    "elfa",
    "orc",
    "goblin",
    "halfling",
    "hobbit",
    "gnomo",
    "draconato",
    "tiefling",
    "tabaxi",
    "taverna",
    "taberna",
    "cidade",
    "npc",
    "personagem",
    "ficha",
    "rpg",
    "tabuleiro",
    "boardgame",
    "combate",
    "magia",
    "morte",
    "dano",
    "turno",
    "iniciativa",
    "descanso",
    "nivel",
    "dado",
    "dados",
}

DOMAIN_SUBSTANTIVE_CUES = {
    "regra",
    "regras",
    "manual",
    "manuais",
    "livro",
    "combate",
    "magia",
    "magias",
    "ficha",
    "personagem",
    "campanha",
    "mesa",
    "dado",
    "dados",
    "d20",
    "d6",
    "d8",
    "d10",
    "d12",
    "d100",
    "atributo",
    "atributos",
    "pericia",
    "classe",
    "classes",
    "raca",
    "racas",
    "turno",
    "iniciativa",
    "descanso",
    "dano",
    "morte",
    "nivel",
    "boardgame",
    "boardgames",
    "tabuleiro",
    "app",
    "aplicativo",
    "painel",
    "plataforma",
    "tableforge",
    "configuracoes",
    "menu",
    "tema",
    "reserva",
    "evento",
    "moeda",
    "cara",
    "coroa",
    "taverna",
    "sorteia",
    "rola",
    "rolar",
}


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def collapse_repeated_letters(word: str) -> str:
    collapsed = re.sub(r"([a-z])\1{2,}", r"\1\1", word)
    return re.sub(r"([aeiou])\1+", r"\1", collapsed)


def normalize_colloquial_pt(text: str) -> str:
    ascii_lower = strip_accents(text.lower())
    ascii_lower = re.sub(r"\bc/\b", " com ", ascii_lower)
    ascii_lower = re.sub(r"\bs/\b", " sem ", ascii_lower)
    raw_tokens = re.findall(r"[a-z0-9&+\-]+", ascii_lower)
    normalized_tokens: List[str] = []
    total = len(raw_tokens)
    for index, token in enumerate(raw_tokens):
        cleaned = collapse_repeated_letters(token)
        next_token = collapse_repeated_letters(raw_tokens[index + 1]) if index + 1 < total else ""
        next_mapped = SLANG_TOKEN_MAP.get(next_token, next_token)
        if cleaned == "mim" and next_mapped in MIM_VERB_FOLLOWERS:
            normalized_tokens.append("me")
            continue
        if cleaned == "d" and (next_mapped in DE_PREPOSITION_FOLLOWERS or len(next_mapped) >= 4):
            if not re.match(r"^\d+$", next_mapped):
                normalized_tokens.append("de")
                continue
        if cleaned == "n" and next_mapped in {"e", "era", "seria", "to", "estou", "quero", "sei", "tem", "tenho", "posso", "pode"}:
            normalized_tokens.append("nao")
            continue
        mapped = SLANG_TOKEN_MAP.get(cleaned, cleaned)
        normalized_tokens.extend(mapped.split())
    return " ".join(normalized_tokens)


def phonetic_key(text: str) -> str:
    base = strip_accents(text.lower())
    base = re.sub(r"[^a-z0-9\s]", " ", base)
    words: List[str] = []
    for word in base.split():
        if not word:
            continue
        w = word
        w = w.replace("ph", "f").replace("th", "t").replace("sh", "x").replace("ch", "x")
        w = w.replace("qu", "k").replace("ck", "k").replace("lh", "l").replace("nh", "n")
        w = w.replace("dungeons", "danjons").replace("dungeon", "danjon")
        w = w.replace("dragons", "dragons").replace("dragon", "dragon")
        w = w.replace("h", "")
        w = w.replace("y", "i").replace("w", "v")
        w = re.sub(r"c(?=[eiy])", "s", w)
        w = w.replace("c", "k").replace("ss", "s").replace("rr", "r")
        w = re.sub(r"g(?=[eiy])", "j", w)
        w = re.sub(r"z$", "s", w)
        w = re.sub(r"[mn](?=[bpdtgkfsxvj]|$)", "n", w)
        w = w.replace("au", "o").replace("ou", "o").replace("ai", "i").replace("ei", "e")
        w = re.sub(r"([a-z0-9])\1+", r"\1", w)
        if w:
            words.append(w)
    return " ".join(words)


def char_ngrams(text: str, sizes: Sequence[int] = (3, 4)) -> List[str]:
    compact = re.sub(r"\s+", " ", strip_accents(text.lower()).strip())
    if not compact:
        return []
    padded = f"^{compact}$"
    grams: List[str] = []
    for size in sizes:
        if len(padded) < size:
            grams.append(padded)
        else:
            grams.extend(padded[idx : idx + size] for idx in range(len(padded) - size + 1))
    return grams


def string_similarity(left: str, right: str) -> float:
    norm_left = strip_accents(left.lower()).strip()
    norm_right = strip_accents(right.lower()).strip()
    if not norm_left or not norm_right:
        return 0.0
    if norm_left == norm_right:
        return 1.0
    phon_left = phonetic_key(norm_left)
    phon_right = phonetic_key(norm_right)
    if phon_left and phon_left == phon_right and len(phon_left) >= 4:
        return 0.96
    seq_raw = SequenceMatcher(None, norm_left, norm_right).ratio()
    seq_phon = SequenceMatcher(None, phon_left, phon_right).ratio() if phon_left and phon_right else 0.0
    grams_left = set(char_ngrams(norm_left, (3,)))
    grams_right = set(char_ngrams(norm_right, (3,)))
    union = len(grams_left | grams_right)
    jaccard = (len(grams_left & grams_right) / union) if union else 0.0
    return max(seq_raw, 0.94 * seq_phon, 0.55 * max(seq_raw, seq_phon) + 0.45 * jaccard)


@dataclass(frozen=True)
class SemanticMatch:
    intent: str
    score: float
    margin: float
    detail: Optional[str] = None


@dataclass(frozen=True)
class PrototypeSpec:
    intent: str
    text: str
    detail: Optional[str] = None


INTENT_PROTOTYPES: Tuple[PrototypeSpec, ...] = (
    PrototypeSpec("greeting", "oi ignis tudo bem com voce"),
    PrototypeSpec("greeting", "ola mestre da forja bom dia boa tarde boa noite"),
    PrototypeSpec("greeting", "opa mano beleza tranquilo suave por ai"),
    PrototypeSpec("greeting", "valeu obrigado pela ajuda ate mais tchau"),
    PrototypeSpec("greeting", "quem e voce qual seu nome o que voce faz"),
    PrototypeSpec("platform", "como criar uma campanha ou mesa no aplicativo tableforge"),
    PrototypeSpec("platform", "onde fica o menu de configuracoes engrenagem no app"),
    PrototypeSpec("platform", "como mudar o tema modo escuro claro no aplicativo"),
    PrototypeSpec("platform", "onde troco a aparencia cor skin dos dados 3d e efeitos sonoros no app"),
    PrototypeSpec("platform", "como desativar vibracao retorno tatil das teclas e ocultar botao flutuante do ignis"),
    PrototypeSpec("platform", "como reservar uma mesa fisica em loja parceira espaco fisico no tableforge"),
    PrototypeSpec("platform", "como criar mesa de tabuleiro e usar placar ao vivo na plataforma"),
    PrototypeSpec("platform", "como configurar preferencias de jogo e matchmaking match score no perfil"),
    PrototypeSpec("platform", "como enviar feedback reportar bug suporte ou ver termos de uso no app"),
    PrototypeSpec("platform", "como gerenciar espaco mesas reservas anuncios no painel administrativo de lojista"),
    PrototypeSpec("platform", "quero criar e salvar a ficha aqui na plataforma no aplicativo"),
    PrototypeSpec("platform", "como tirar barulho som e tremedeira vibracao das teclas"),
    PrototypeSpec("platform", "onde acha loja parceira mesa presencial perto de mim no mapa explorar"),
    PrototypeSpec("platform", "como trocar foto senha idioma conta comercial no perfil"),
    PrototypeSpec("system_list", "quais sistemas de rpg voce tem regras indexadas e conhece"),
    PrototypeSpec("system_list", "lista os rpgs e compendios que voce sabe na forja"),
    PrototypeSpec("system_list", "que sistemas de rpg tem ai pra consultar regra"),
    PrototypeSpec("boardgame_capability", "voce sabe regras de jogos de tabuleiro boardgames"),
    PrototypeSpec("boardgame_capability", "conhece manuais de board game jogo de tabuleiro tambem"),
    PrototypeSpec("character_creation", "me ajuda a criar montar um personagem novo"),
    PrototypeSpec("character_creation", "como criar um personagem fazer uma ficha de heroi"),
    PrototypeSpec("character_creation", "quero forjar construir um personagem me ajuda"),
    PrototypeSpec("ambiguous_mechanic", "como funciona o teste de morte salvaguarda contra a morte", "teste de morte"),
    PrototypeSpec("ambiguous_mechanic", "quando zera a vida 0 pv teste contra morte como faz", "teste de morte"),
    PrototypeSpec("ambiguous_mechanic", "como funciona o combate regras e fases de combate", "combate"),
    PrototypeSpec("ambiguous_mechanic", "como faz pra atacar e lutar na batalha regras de combate", "combate"),
    PrototypeSpec("ambiguous_mechanic", "como funciona o descanso curto e descanso longo regras de descanso", "descanso"),
    PrototypeSpec("ambiguous_mechanic", "como recuperar vida descansando regra de descanso", "descanso"),
    PrototypeSpec("ambiguous_mechanic", "como funciona a iniciativa rolagem e regras de iniciativa", "iniciativa"),
    PrototypeSpec("ambiguous_mechanic", "como calcula o dano rolagem e calculo de dano", "cálculo de dano"),
    PrototypeSpec("ambiguous_mechanic", "como se pontua como ganha vence condicoes de vitoria e desempate", "pontuação e vitória"),
    PrototypeSpec("ambiguous_mechanic", "como faz ponto pra ganhar vencer a partida", "pontuação e vitória"),
    PrototypeSpec("ambiguous_mechanic", "o que eu posso fazer no meu turno quantas acoes no turno", "ações no turno"),
    PrototypeSpec("ambiguous_mechanic", "como funciona a magia regras espacos e circulos de magia", "magias"),
    PrototypeSpec("ambiguous_mechanic", "como conjurar soltar lancar feiticaria e magia", "magias"),
    PrototypeSpec("ambiguous_mechanic", "como subir passar de nivel progressao de nivel upar", "progressão de nível"),
    PrototypeSpec("ambiguous_mechanic", "quais sao as classes e quais sao as racas disponiveis", "classes e raças"),
    PrototypeSpec("tool_coin", "joga cara ou coroa lanca gira uma moeda pra mim"),
    PrototypeSpec("tool_coin", "flip a coin tira na moedinha cara ou coroa"),
    PrototypeSpec("tool_dice", "rola um dado de vinte lados d20 com vantagem desvantagem pra mim"),
    PrototypeSpec("tool_dice", "joga lanca sorteia dados 2d6 mais 3 ou atributos 4d6 da ficha"),
    PrototypeSpec("tool_turn_order", "sorteia define embaralha a ordem de turno e iniciativa entre os jogadores"),
    PrototypeSpec("tool_pick_option", "quem comeca joga vai primeiro sorteia escolhe um entre esses nomes"),
    PrototypeSpec("tool_name", "gera cria sugere me da ideias de nome de taverna anao elfo tiefling tabaxi npc personagem"),
    PrototypeSpec("rules", "qual o tema a historia e lore da campanha curse of strahd"),
    PrototypeSpec("rules", "o que significa um turno conceito geral em jogos de mesa"),
    PrototypeSpec("rules", "como funciona furtividade agarrar ataque de oportunidade e magias no sistema"),
    PrototypeSpec("rules", "regras de preparacao cartas especiais movimentacao e vitoria desse jogo"),
)

HASH_VECTOR_DIM = 2048


def build_hashed_ngram_vector(text: str) -> np.ndarray:
    normalized = normalize_colloquial_pt(text)
    phonetic = phonetic_key(normalized)
    vec = np.zeros(HASH_VECTOR_DIM, dtype=np.float32)
    tokens = normalized.split()
    features: List[Tuple[str, float]] = []
    for token in tokens:
        features.append((f"w:{token}", 1.35))
    for idx in range(len(tokens) - 1):
        features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", 1.5))
    for phon_token in phonetic.split():
        features.append((f"p:{phon_token}", 1.15))
    for gram in char_ngrams(normalized, (3, 4)):
        features.append((f"c:{gram}", 0.55))
    for feature, weight in features:
        digest = zlib.crc32(feature.encode("utf-8"))
        bucket = digest % HASH_VECTOR_DIM
        sign = 1.0 if ((digest >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class SemanticClassifier:
    def __init__(self, prototypes: Sequence[PrototypeSpec] = INTENT_PROTOTYPES) -> None:
        self._prototypes = list(prototypes)
        self._ngram_matrix = np.vstack([build_hashed_ngram_vector(spec.text) for spec in self._prototypes])
        self._dense_matrix: Optional[np.ndarray] = None
        self._dense_embeddings_id: Optional[int] = None

    def _ensure_dense_matrix(self, embeddings: Optional[Any]) -> Optional[np.ndarray]:
        if embeddings is None:
            return None
        emb_id = id(embeddings)
        if self._dense_matrix is not None and self._dense_embeddings_id == emb_id:
            return self._dense_matrix
        try:
            vectors = [self._embed_query_vector(embeddings, normalize_colloquial_pt(spec.text)) for spec in self._prototypes]
            if any(vec is None for vec in vectors):
                return None
            self._dense_matrix = np.vstack([vec for vec in vectors if vec is not None])
            self._dense_embeddings_id = emb_id
            return self._dense_matrix
        except Exception as error:
            logger.warning("Classificador semântico operando apenas com n-gramas locais: %s", error)
            return None

    @staticmethod
    def _embed_query_vector(embeddings: Any, text: str) -> Optional[np.ndarray]:
        raw = embeddings.embed_query(text)
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            return None
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        return arr

    def score_intents(self, question: str, embeddings: Optional[Any] = None) -> List[SemanticMatch]:
        normalized = normalize_colloquial_pt(question)
        if not normalized:
            return [SemanticMatch("greeting", 1.0, 1.0, None)]
        q_ngram = build_hashed_ngram_vector(normalized)
        ngram_scores = self._ngram_matrix @ q_ngram

        dense_matrix = self._ensure_dense_matrix(embeddings)
        if dense_matrix is not None:
            try:
                q_dense = self._embed_query_vector(embeddings, normalized)
                if q_dense is not None and q_dense.shape[0] == dense_matrix.shape[1]:
                    dense_scores = dense_matrix @ q_dense
                    combined = 0.68 * dense_scores + 0.32 * ngram_scores
                else:
                    combined = ngram_scores
            except Exception:
                combined = ngram_scores
        else:
            combined = ngram_scores

        best_by_intent: Dict[str, Tuple[float, Optional[str]]] = {}
        for idx, spec in enumerate(self._prototypes):
            score = float(combined[idx])
            previous = best_by_intent.get(spec.intent)
            if previous is None or score > previous[0]:
                best_by_intent[spec.intent] = (score, spec.detail)

        ordered = sorted(best_by_intent.items(), key=lambda item: item[1][0], reverse=True)
        second_score = ordered[1][1][0] if len(ordered) > 1 else 0.0
        matches: List[SemanticMatch] = []
        for idx, (intent, (score, detail)) in enumerate(ordered):
            runner_up = second_score if idx == 0 else ordered[0][1][0]
            matches.append(SemanticMatch(intent=intent, score=score, margin=score - runner_up, detail=detail))
        return matches

    def classify(self, question: str, embeddings: Optional[Any] = None) -> SemanticMatch:
        return self.score_intents(question, embeddings=embeddings)[0]

    def match_for(self, question: str, intent: str, embeddings: Optional[Any] = None) -> Optional[SemanticMatch]:
        for item in self.score_intents(question, embeddings=embeddings):
            if item.intent == intent:
                return item
        return None


DEFAULT_SEMANTIC_CLASSIFIER = SemanticClassifier()


def has_substantive_domain_cue(question: str) -> bool:
    normalized = normalize_colloquial_pt(question)
    tokens = set(normalized.split())
    if tokens & DOMAIN_SUBSTANTIVE_CUES:
        return True
    return any(re.match(r"^\d*d\d+$", tok) is not None for tok in tokens)


def rank_candidates_semantically(
    query: str,
    candidates: Iterable[Tuple[str, str]],
    embeddings: Optional[Any] = None,
) -> List[Tuple[str, float]]:
    items = list(candidates)
    if not items:
        return []
    normalized_query = normalize_colloquial_pt(query)
    lexical_scores = [string_similarity(normalized_query, label) for _, label in items]
    if embeddings is not None and len(items) <= 30:
        try:
            q_vec = SemanticClassifier._embed_query_vector(embeddings, normalized_query)
            if q_vec is not None:
                c_vecs = [SemanticClassifier._embed_query_vector(embeddings, normalize_colloquial_pt(label)) for _, label in items]
                if all(v is not None and v.shape == q_vec.shape for v in c_vecs):
                    mat = np.vstack([v for v in c_vecs if v is not None])
                    dense_scores = mat @ q_vec
                    lexical_scores = [0.55 * float(dense_scores[i]) + 0.45 * lexical_scores[i] for i in range(len(items))]
        except Exception:
            pass
    best_by_key: Dict[str, float] = {}
    for (key, _), score in zip(items, lexical_scores):
        if key not in best_by_key or score > best_by_key[key]:
            best_by_key[key] = score
    return sorted(best_by_key.items(), key=lambda pair: pair[1], reverse=True)
