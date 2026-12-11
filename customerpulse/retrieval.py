"""Okapi BM25 ranking of emails and customers.

English text is split into lowercase word tokens with a small stopword list.
Chinese text has no spaces, so each run of Han characters is indexed as
overlapping character bigrams (a single character stays a unigram). The index
is built once over a batch of emails; queries are scored against it with
BM25 and the Lucene-style non-negative IDF.
"""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .preprocessing import sentences

_TOKEN = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*|[\u3400-\u4dbf\u4e00-\u9fff]+")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
STOPWORDS = frozenset("""
a an and are as at be been but by can could do for from had has have i if in into is it its
let me my of on or our please so than that the their them then there these they this those to
us was we were will with would you your
""".split())


def tokenize(text):
    """Return index terms for English and Chinese text, in reading order."""
    text = text.casefold()
    tokens = []
    for piece in _TOKEN.findall(text):
        if _HAN.fullmatch(piece):
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1))
        elif piece not in STOPWORDS:
            tokens.append(piece)
    return tokens


@dataclass(frozen=True)
class EmailHit:
    email_id: str
    customer_id: str
    date: str
    subject: str
    score: float
    matched_terms: tuple[str, ...]
    snippet: str
    snippet_start: int
    snippet_end: int


@dataclass(frozen=True)
class CustomerHit:
    customer_id: str
    score: float
    matching_emails: int
    best_email_id: str


class BM25Index:
    """Rank a fixed batch of emails for free-text queries.

    k1 controls term-frequency saturation; b controls document-length
    normalization. Subject and body are indexed together.
    """

    def __init__(self, emails, *, k1=1.2, b=0.75, product_aliases=None):
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError('k1 must be >= 0 and b must be between 0 and 1')
        self.emails = list(emails)
        self.k1, self.b = k1, b
        self._by_id = {e.email_id: i for i, e in enumerate(self.emails)}
        self._tf = [Counter(tokenize(e.subject + "\n" + e.body)) for e in self.emails]
        self._length = [sum(tf.values()) for tf in self._tf]
        self._avgdl = (sum(self._length) / len(self._length)) if self._length else 0.0
        self._df = Counter(term for tf in self._tf for term in tf)
        # Query expansion: an alias of a product brings in that product's other aliases,
        # so "InventoryPro" also retrieves Chinese mail that writes "库存通".
        self._aliases = [[tuple(tokenize(a)) for a in names] for names in (product_aliases or {}).values()]

    def __len__(self):
        return len(self.emails)

    def idf(self, term):
        n, df = len(self.emails), self._df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def expand(self, query):
        terms = tokenize(query)
        extra = []
        for group in self._aliases:
            if any(alias and _contains(terms, alias) for alias in group):
                extra.extend(t for alias in group for t in alias)
        return terms + [t for t in extra if t not in terms]

    def _score(self, index, query_tf):
        tf, length = self._tf[index], self._length[index]
        norm = self.k1 * (1 - self.b + self.b * length / self._avgdl) if self._avgdl else self.k1
        total = 0.0
        for term, qtf in query_tf.items():
            f = tf.get(term, 0)
            if f:
                total += qtf * self.idf(term) * f * (self.k1 + 1) / (f + norm)
        return total

    def _rank(self, query_tf, top_k, exclude=None):
        scored = []
        for i in range(len(self.emails)):
            if i == exclude:
                continue
            score = self._score(i, query_tf)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda pair: (-pair[0], self.emails[pair[1]].email_id))
        return [self._hit(i, score, query_tf) for score, i in scored[:top_k]]

    def _hit(self, index, score, query_tf):
        email = self.emails[index]
        matched = tuple(sorted(t for t in query_tf if t in self._tf[index]))
        best = (0, "", 0, 0)
        for text, start, end in sentences(email.body):
            overlap = len(set(tokenize(text)) & set(query_tf))
            if overlap > best[0]:
                best = (overlap, text, start, end)
        return EmailHit(email.email_id, email.customer_id, email.date, email.subject,
                        round(score, 4), matched, best[1], best[2], best[3])

    def search(self, query, top_k=10):
        """Return emails ranked by BM25 score; emails sharing no query term are omitted."""
        if top_k < 1:
            raise ValueError('top_k must be at least 1')
        return self._rank(Counter(self.expand(query)), top_k)

    def related(self, email_id, top_k=5, max_terms=25):
        """Rank other emails by similarity to one email.

        The query is the email's own most distinctive terms (term frequency × IDF),
        which keeps long emails from turning every common word into a query term.
        """
        if email_id not in self._by_id:
            raise ValueError(f'Unknown email_id: {email_id}')
        index = self._by_id[email_id]
        weights = sorted(self._tf[index].items(), key=lambda kv: (-kv[1] * self.idf(kv[0]), kv[0]))
        query_tf = Counter(dict(weights[:max_terms]))
        return self._rank(query_tf, top_k, exclude=index)

    def rank_customers(self, query, top_k=10):
        """Aggregate email scores per customer (CombSUM: the sum of matching email scores).

        Summing rewards customers whose mail repeatedly concerns the query topic,
        not only the customer with the single best-matching message.
        """
        hits = self._rank(Counter(self.expand(query)), len(self.emails))
        totals, counts, best = defaultdict(float), Counter(), {}
        for hit in hits:
            totals[hit.customer_id] += hit.score
            counts[hit.customer_id] += 1
            best.setdefault(hit.customer_id, hit.email_id)
        ranked = sorted(totals, key=lambda c: (-totals[c], c))
        return [CustomerHit(c, round(totals[c], 4), counts[c], best[c]) for c in ranked[:top_k]]


def _contains(terms, phrase):
    n = len(phrase)
    return any(tuple(terms[i:i + n]) == phrase for i in range(len(terms) - n + 1))
