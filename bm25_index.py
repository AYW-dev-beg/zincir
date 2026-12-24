
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .i18n import t

FIELDS = ("title", "text")
_TR_UPPER = str.maketrans({"İ": "i", "I": "ı"})


def tr_lower(text: str) -> str:
    """Türkçeye uygun küçük harf: İ->i, I->ı. str.lower() 'İ'yi 'i̇' (i + birleşik nokta) yapar ve sözcüğü böler."""
    return text.translate(_TR_UPPER).lower().replace("\u0307", "")


def tokenize(text: str, stem_len: int = 0) -> list[str]:
    """Küçük harfe çevirip sözcüklere böler. stem_len > 0 ise her sözcüğün ilk stem_len harfi alınır
    (hafif kök bulma: "modeller", "modelin" -> "model"). 0 = kapalı."""
    words = re.findall(r"\w+", tr_lower(text), flags=re.UNICODE)
    if stem_len and stem_len > 0:
        words = [w[:stem_len] for w in words]
    return words


def parse_query(query: str, stem_len: int = 0) -> tuple[list[str], list[list[str]]]:
    phrases = [
        toks
        for d_q, s_q in re.findall(r'"([^"]+)"|\'([^\']+)\'', query)
        if (toks := tokenize(d_q or s_q, stem_len))
    ]
    remainder = re.sub(r'"[^"]+"|\'[^\']+\'', " ", query)
    return list(dict.fromkeys(tokenize(remainder, stem_len))), phrases


class WeightedBM25Index:
    def __init__(
        self,
        docs: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: float = 2.0,
        text_weight: float = 1.0,
        phrase_boost: float = 1.5,
        stem_len: int = 0,
    ) -> None:
        self.k1, self.b, self.phrase_boost = k1, b, phrase_boost
        self.stem_len = max(0, int(stem_len or 0))
        self.weights = {"title": title_weight, "text": text_weight}
        self.docs = {int(d["id"]): d for d in docs}
        self.n_docs = len(docs)
        self.index: dict[str, dict[str, set[int]]] = {f: defaultdict(set) for f in FIELDS}
        self.pos: dict[str, dict[str, dict[int, list[int]]]] = {f: defaultdict(dict) for f in FIELDS}
        self.tf: dict[str, dict[int, dict[str, int]]] = {f: {} for f in FIELDS}
        self.dl: dict[str, dict[int, int]] = {f: {} for f in FIELDS}

        for doc_id, doc in self.docs.items():
            for f in FIELDS:
                words = tokenize(doc.get(f, ""), self.stem_len)
                counts: dict[str, int] = defaultdict(int)
                by_word: dict[str, list[int]] = defaultdict(list)
                for idx, w in enumerate(words):
                    self.index[f][w].add(doc_id)
                    counts[w] += 1
                    by_word[w].append(idx)
                for w, plist in by_word.items():
                    self.pos[f][w][doc_id] = plist
                self.tf[f][doc_id] = dict(counts)
                self.dl[f][doc_id] = len(words)

        self.avgdl = {
            f: (sum(self.dl[f].values()) / self.n_docs) if self.n_docs else 0.0 for f in FIELDS
        }

    def phrase_count(self, field: str, doc_id: int, tokens: list[str]) -> int:
        if not tokens:
            return 0
        lists = [self.pos[field].get(t, {}).get(doc_id) for t in tokens]
        if any(not p for p in lists):
            return 0
        if len(tokens) == 1:
            return len(lists[0])  # type: ignore[arg-type]
        cur = set(lists[0])  # type: ignore[arg-type]
        for nxt in lists[1:]:
            nxt_set = set(nxt)  # type: ignore[arg-type]
            cur = {p + 1 for p in cur if (p + 1) in nxt_set}
            if not cur:
                return 0
        return len(cur)

    def _field_score(
        self, field: str, doc_id: int, words: list[str], idf_map: dict[str, float]
    ) -> tuple[float, list[str]]:
        avg = self.avgdl[field]
        if not avg or not self.n_docs or not words:
            return 0.0, []
        counts = self.tf[field].get(doc_id, {})
        norm = 1.0 - self.b + self.b * (self.dl[field].get(doc_id, 0) / avg)
        score, matched = 0.0, []
        for w in words:
            freq = counts.get(w, 0)
            if freq:
                matched.append(w)
                score += idf_map[w] * ((freq * (self.k1 + 1.0)) / (freq + self.k1 * norm))
        return score, matched

    def search(self, query: str, require_all: bool = False) -> list[dict]:
        normal_words, phrases = parse_query(query, self.stem_len)
        flat_phrase = [w for p in phrases for w in p]
        terms = list(dict.fromkeys(normal_words + flat_phrase))
        if not terms or not self.n_docs:
            return []

        conds: list[set[int]] = [
            self.index["title"].get(w, set()) | self.index["text"].get(w, set())
            for w in normal_words
        ]
        for p in phrases:
            conds.append({
                did for did in self.docs
                if self.phrase_count("title", did, p) or self.phrase_count("text", did, p)
            })
        if not conds:
            return []

        candidates = set.intersection(*conds) if require_all else set.union(*conds)
        idf_map = {}
        for w in terms:
            df = len(self.index["title"].get(w, set()) | self.index["text"].get(w, set()))
            idf_map[w] = 0.0 if not df else math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

        out = []
        for did in candidates:
            t_raw, t_m = self._field_score("title", did, terms, idf_map)
            x_raw, x_m = self._field_score("text", did, terms, idf_map)
            w_title, w_text = t_raw * self.weights["title"], x_raw * self.weights["text"]

            matched_phrases, p_bonus = [], 0.0
            for p in phrases:
                t_occ = self.phrase_count("title", did, p)
                x_occ = self.phrase_count("text", did, p)
                if t_occ or x_occ:
                    matched_phrases.append(" ".join(p))
                    p_bonus += (
                        t_occ * self.weights["title"] + x_occ * self.weights["text"]
                    ) * self.phrase_boost

            out.append({
                "id": did,
                "title": self.docs[did]["title"],
                "text": self.docs[did]["text"],
                "bm25_score": round(w_title + w_text + p_bonus, 4),
                "matched_phrases": matched_phrases,
                "matched_words": (matched := list(dict.fromkeys(t_m + x_m))),
                # sorgu terimlerinin bu belgede geçen oranı (rag.is_relevant'taki min_coverage ölçütü)
                "bm25_coverage": round(len(matched) / len(terms), 4),
            })
        return sorted(out, key=lambda r: r["bm25_score"], reverse=True)

    def to_dict(self) -> dict:
        return {
            "version": 4,
            "stem_len": self.stem_len,
            "k1": self.k1,
            "b": self.b,
            "weights": self.weights,
            "phrase_boost": self.phrase_boost,
            "n_docs": self.n_docs,
            "avgdl": self.avgdl,
            "docs": {str(k): v for k, v in self.docs.items()},
            "index": {f: {w: sorted(ids) for w, ids in self.index[f].items()} for f in FIELDS},
            "pos": {
                f: {w: {str(did): pl for did, pl in dm.items()} for w, dm in self.pos[f].items()}
                for f in FIELDS
            },
            "tf": {f: {str(did): c for did, c in self.tf[f].items()} for f in FIELDS},
            "dl": {f: {str(did): l for did, l in self.dl[f].items()} for f in FIELDS},
        }

    @classmethod
    def from_dict(cls, p: dict) -> "WeightedBM25Index":
        if int(p.get("version", 0)) < 4:
            raise ValueError(t("bm25.stale_cache"))
        inst = cls.__new__(cls)
        inst.k1, inst.b = float(p["k1"]), float(p["b"])
        inst.weights = {f: float(p["weights"][f]) for f in FIELDS}
        inst.phrase_boost = float(p.get("phrase_boost", 1.5))
        inst.stem_len = int(p.get("stem_len", 0))  # v2 önbellekleri kök bulmasız kurulmuştu
        inst.n_docs = int(p["n_docs"])
        inst.avgdl = {f: float(p["avgdl"][f]) for f in FIELDS}
        inst.docs = {int(k): v for k, v in p["docs"].items()}
        inst.index = {
            f: defaultdict(set, {w: {int(i) for i in ids} for w, ids in p["index"][f].items()})
            for f in FIELDS
        }
        inst.pos = {
            f: defaultdict(
                dict,
                {
                    w: {int(did): [int(x) for x in pl] for did, pl in dm.items()}
                    for w, dm in p.get("pos", {}).get(f, {}).items()
                },
            )
            for f in FIELDS
        }
        inst.tf = {
            f: {int(did): {w: int(c) for w, c in cnt.items()} for did, cnt in p["tf"][f].items()}
            for f in FIELDS
        }
        inst.dl = {
            f: {int(did): int(l) for did, l in p["dl"][f].items()} for f in FIELDS
        }
        return inst

    def matches_params(self, **params) -> bool:
        """Önbellekteki indeks bu parametrelerle mi kurulmuş? (ayar değişince önbellek yeniden kurulur)"""
        current = {
            "k1": self.k1, "b": self.b, "stem_len": self.stem_len, "phrase_boost": self.phrase_boost,
            "title_weight": self.weights["title"], "text_weight": self.weights["text"],
        }
        defaults = {"k1": 1.5, "b": 0.75, "stem_len": 0, "phrase_boost": 1.5, "title_weight": 2.0, "text_weight": 1.0}
        wanted = {**defaults, **params}
        return all(float(current[k]) == float(wanted[k]) for k in current)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "WeightedBM25Index":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

