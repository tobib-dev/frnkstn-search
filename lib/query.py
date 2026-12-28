"""Conservative corpus spelling correction and configurable local query rewriting."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from lib.search_utils import STOPWORDS, TOKEN_PATTERN, tokenize

ALIASES_PATH = Path(__file__).resolve().parents[1] / "data" / "query_aliases.json"
PROTECTED = re.compile(
    r'"[^"\n]*"|`[^`\n]*`|https?://\S+|\b\w+(?:[@/_:.\\-]\w+)+|\b\w*\d\w*\b'
)


def one_edit_apart(left: str, right: str) -> bool:
    """One insertion, deletion, substitution, or adjacent transposition."""
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        differences = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
        return len(differences) == 1 or (
            len(differences) == 2 and differences[1] == differences[0] + 1
            and left[differences[0]] == right[differences[1]]
            and left[differences[1]] == right[differences[0]]
        )
    short, long = sorted((left, right), key=len)
    position = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    return short[position:] == long[position + 1:]


@dataclass(frozen=True)
class QueryPlan:
    original: str
    corrected: str
    keyword: str
    semantic: str
    corrections: dict[str, str]
    expansions: list[str]

    def to_dict(self):
        return asdict(self)


class QueryProcessor:
    def __init__(self, aliases: dict[str, str] | None = None):
        self.aliases = json.loads(ALIASES_PATH.read_text()) if aliases is None else aliases
        if not isinstance(self.aliases, dict) or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str) or not value.strip()
            for key, value in self.aliases.items()
        ):
            raise ValueError("query aliases must map nonempty strings to nonempty strings")

    def prepare(self, query: str, vocabulary: dict[str, int] | None = None, *,
                correct=True, rewrite=True) -> QueryPlan:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        vocabulary = vocabulary or {}
        protected = [match.span() for match in PROTECTED.finditer(query)]
        corrections = {}

        def replace(match):
            original = match.group()
            term = original.casefold()
            if (not correct or term in vocabulary or term in STOPWORDS or term in self.aliases
                    or not term.isalpha() or not 4 <= len(term) <= 64
                    or any(start <= match.start() < end for start, end in protected)):
                return original
            candidates = [word for word in vocabulary
                          if abs(len(word) - len(term)) <= 1 and one_edit_apart(term, word)]
            candidates.sort(key=lambda word: (-vocabulary[word], word))
            if not candidates or len(candidates) > 1 and vocabulary[candidates[0]] == vocabulary[candidates[1]]:
                return original
            corrections[original] = candidates[0]
            return candidates[0]

        corrected = TOKEN_PATTERN.sub(replace, query)
        expansions = []
        if rewrite:
            searchable = PROTECTED.sub(
                lambda match: match.group() if match.group().casefold() in self.aliases else " ", corrected
            ).casefold()
            for alias, expansion in self.aliases.items():
                if re.search(r"(?<!\w)" + re.escape(alias.casefold()) + r"(?!\w)", searchable):
                    if expansion not in expansions:
                        expansions.append(expansion)
        semantic = " ".join([corrected.strip(), *expansions]).strip()
        keyword_terms = dict.fromkeys(tokenize(" ".join([query, corrected, *expansions])))
        return QueryPlan(query, corrected, " ".join(keyword_terms), semantic, corrections, expansions)
