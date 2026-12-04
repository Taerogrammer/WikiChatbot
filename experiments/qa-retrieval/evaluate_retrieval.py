#!/usr/bin/env python3
"""Evaluate information retrieval on the uploaded KorQuAD 1.0 dev set.

The candidate documents are KorQuAD dev paragraphs, NOT live Wikipedia pages.
TF-IDF uses the same word-level TfidfVectorizer idea as original app.py,
but fits once over the fixed corpus to make scores comparable across documents.
No answers are used to fit the unsupervised vectorizers.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize


def load_corpus(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    paras, questions = [], []
    for article_id, article in enumerate(raw['data']):
        for p in article['paragraphs']:
            pid = len(paras)
            paras.append({'pid': pid, 'article_id': article_id, 'title': article['title'], 'context': p['context']})
            for qa in p['qas']:
                questions.append({'id': qa['id'], 'question': qa['question'],
                                  'answers': [a['text'] for a in qa['answers']],
                                  'pid': pid, 'article_id': article_id})
    return paras, questions


def rerank(paragraphs, queries, scope='corpus', batch_size=128):
    """Return rows with ranked paragraph IDs for each query and each retrieval method."""
    docs = [p['context'] for p in paragraphs]
    question_texts = [q['question'] for q in queries]
    tfidf = TfidfVectorizer()  # close to original project, word-level tokenization
    count = CountVectorizer()
    dm = {'tfidf': tfidf.fit_transform(docs),
          'count': normalize(count.fit_transform(docs))}
    qm = {'tfidf': tfidf.transform(question_texts),
          'count': normalize(count.transform(question_texts))}
    all_ids = np.arange(len(paragraphs))
    by_article = defaultdict(list)
    for p in paragraphs:
        by_article[p['article_id']].append(p['pid'])
    result = []
    for start in range(0, len(queries), batch_size):
        stop = min(start+batch_size,len(queries))
        scores = {key: (qm[key][start:stop] @ dm[key].T).toarray()
                  for key in dm}
        for i, query in enumerate(queries[start:stop]):
            cand = (np.array(by_article[query['article_id']], dtype=int)
                    if scope == 'article' else all_ids)
            choices = {'first': cand[:10].tolist()}
            true_ranks = {'first': int(np.flatnonzero(cand == query['pid'])[0]) + 1}
            for key in ('count','tfidf'):
                local_score = scores[key][i, cand]
                # Stable sort: identical scores keep paragraph source order
                ranked = cand[np.argsort(-local_score, kind='stable')]
                choices[key] = ranked[:10].tolist()
                true_ranks[key] = int(np.flatnonzero(ranked == query['pid'])[0]) + 1
            result.append({'id': query['id'], 'pid': query['pid'],
                           'article_id': query['article_id'], 'gold_ranks': true_ranks,
                           'rankings': choices})
    return result


def score_retrieval(results):
    metrics = {}
    for method in ('first','count','tfidf'):
        ranks = [row['gold_ranks'][method] for row in results]
        metrics[method] = {
            'recall_at_1_percent': round(100*sum(r<=1 for r in ranks)/len(ranks),2),
            'recall_at_3_percent': round(100*sum(r<=3 for r in ranks)/len(ranks),2),
            'recall_at_5_percent': round(100*sum(r<=5 for r in ranks)/len(ranks),2),
            'mrr': round(sum(1.0/r for r in ranks)/len(ranks),4),
        }
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/KorQuAD_v1.0_dev.json')
    p.add_argument('--scope', choices=['corpus','article'], default='corpus')
    p.add_argument('--limit', type=int, default=0, help='0 = all questions')
    p.add_argument('--output', default='results/retrieval_corpus.json')
    args = p.parse_args()
    paras, qs = load_corpus(args.data)
    if args.limit: qs = qs[:args.limit]
    rows = rerank(paras, qs, scope=args.scope)
    summary = {
        'scope': args.scope, 'questions': len(rows), 'paragraphs': len(paras),
        'articles': len(set(p['article_id'] for p in paras)),
        'methods': score_retrieval(rows),
        'caveat': 'Question source paragraph is treated as gold; candidate pool is KorQuAD, not Wikipedia. TF-IDF is corpus-fitted (original app.py refits for each pair).'
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'summary':summary, 'rankings':rows}, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved:', output)

if __name__ == '__main__':
    main()
