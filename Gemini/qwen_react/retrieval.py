"""BM25 retrieval over QUESTION TEXT ONLY; plans are returned after ranking."""
import copy
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def tokens(text):
    text = unicodedata.normalize('NFKD', text.casefold().replace('đ', 'd'))
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return re.findall(r'[^\W_]+', text, re.UNICODE)


class QuestionBM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = documents
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = []
        self.keys = []
        seen = set()
        for index, doc in enumerate(documents):
            if doc['id'] in seen:
                raise ValueError('Duplicate RAG document ID: ' + doc['id'])
            seen.add(doc['id'])
            question = doc.get('question')
            if question is None:
                first_line = doc['text'].splitlines()[0]
                if not first_line.startswith('Câu hỏi: '):
                    raise ValueError('RAG chunk must begin with Câu hỏi: or have a question field')
                question = first_line[len('Câu hỏi: '):]
            terms = tokens(question)
            if not terms:
                raise ValueError('Empty RAG question: ' + doc['id'])
            self.keys.append(' '.join(terms))
            self.lengths.append(len(terms))
            for term, count in Counter(terms).items():
                self.postings[term].append((index, count))
        if not documents:
            raise ValueError('Empty RAG corpus')
        self.average_length = sum(self.lengths) / len(self.lengths)

    @classmethod
    def from_path(cls, path):
        raw = Path(path).read_bytes()
        index = cls([json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()])
        index.source_sha256 = hashlib.sha256(raw).hexdigest()
        return index

    def search(self, question, question_id=None, top_k=3):
        query_terms = tokens(question)
        query_key = ' '.join(query_terms)
        scores = defaultdict(float)
        size = len(self.documents)
        for term in set(query_terms):
            posting = self.postings.get(term, [])
            idf = math.log(1 + (size - len(posting) + 0.5) / (len(posting) + 0.5))
            for index, frequency in posting:
                denominator = frequency + self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average_length)
                scores[index] += idf * frequency * (self.k1 + 1) / denominator
        # Stable tie-break by ID; no arbitrary zero-score examples are injected.
        ranked = sorted(scores, key=lambda i: (-scores[i], self.documents[i]['id']))
        results = []
        for index in ranked:
            doc = self.documents[index]
            if doc['id'] == question_id or self.keys[index] == query_key:
                continue
            # Explicit allowlist excludes reference answers/observations/row counts.
            meta = doc.get('metadata', doc)
            results.append({'id': doc['id'], 'score': scores[index],
                            'question': doc.get('question') or doc['text'].splitlines()[0][len('Câu hỏi: '):],
                            'text': doc.get('text', doc.get('retrieval_text', '')),
                            'metadata': {k: copy.deepcopy(meta[k]) for k in ('business_id', 'as_of_date', 'intent', 'kind') if k in meta}})
            if len(results) == top_k:
                break
        return results
