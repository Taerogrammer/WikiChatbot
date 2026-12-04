#!/usr/bin/env python3
"""Evaluate count, TF-IDF/BM25 Top-1 and Top-3 extractive QA.

Uses SAME public mBERT-KorQuAD checkpoint and SAME random 200 questions
as evaluate_qa_v2.py --sample 200 --seed 42.
Top-3 selects the BERT span with highest raw start+end logit SUM over all
three passages. This is a heuristic, not calibrated passage probabilities.
Output contains EM/F1, passage recall, latency, and paired win/loss examples.
"""
import argparse
import json
import math
import random
import time
import unicodedata
from collections import Counter
from pathlib import Path

from evaluate_retrieval import load_corpus


def normalize(text):
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c.lower() for c in text).split())


def em_f1(pred, ref):
    a, b = normalize(pred), normalize(ref)
    em = int(a == b)
    aa, bb = a.split(), b.split()
    if not aa or not bb:
        return em, float(aa == bb)
    overlap = sum((Counter(aa) & Counter(bb)).values())
    if overlap == 0:
        return em, 0.0
    precision, recall = overlap / len(aa), overlap / len(bb)
    return em, 2 * precision * recall / (precision + recall)


def predict_with_score(model, tokenizer, device, question, context, max_length=384,
                       stride=128, n_best=20, max_answer_length=30):
    import torch
    encoded = tokenizer(question, context, return_tensors='pt',
                        max_length=max_length, truncation='only_second',
                        return_overflowing_tokens=True, return_offsets_mapping=True,
                        stride=stride, padding='max_length')
    offsets = encoded.pop('offset_mapping')
    encoded.pop('overflow_to_sample_mapping', None)
    seq_ids = [encoded.sequence_ids(i) for i in range(len(encoded['input_ids']))]
    best = ('', float('-inf'))
    batch_size = 2 if device.type == 'cpu' else 8
    with torch.inference_mode():
        for start in range(0, len(encoded['input_ids']), batch_size):
            end = min(start + batch_size, len(encoded['input_ids']))
            batch = {k: v[start:end].to(device) for k, v in encoded.items()}
            outputs = model(**batch)
            start_logits, end_logits = outputs.start_logits.cpu(), outputs.end_logits.cpu()
            for local in range(end-start):
                window = start + local
                valid = {i for i, s in enumerate(seq_ids[window])
                         if s == 1 and offsets[window][i][1] > offsets[window][i][0]}
                top_starts = torch.topk(start_logits[local], k=min(n_best, len(start_logits[local]))).indices.tolist()
                top_ends = torch.topk(end_logits[local], k=min(n_best, len(end_logits[local]))).indices.tolist()
                for a in top_starts:
                    if a not in valid:
                        continue
                    for b in top_ends:
                        if b not in valid or b < a or b-a+1 > max_answer_length:
                            continue
                        score = float(start_logits[local, a] + end_logits[local, b])
                        if score > best[1]:
                            char_a = int(offsets[window][a][0])
                            char_b = int(offsets[window][b][1])
                            best = (context[char_a:char_b], score)
    return best


def selected_candidates(q, ranked, mode):
    if mode == 'gold':
        return [q['pid']]
    source = mode.replace('_top3', '')
    return ranked[source][:3] if mode.endswith('_top3') else ranked[source][:1]


def result_summary(all_rows, modes):
    summary = {}
    for mode in modes:
        values = [row['modes'][mode] for row in all_rows]
        n = len(values)
        summary[mode] = {
            'em_percent': round(100 * sum(x['em'] for x in values) / n, 2),
            'f1_percent': round(100 * sum(x['f1'] for x in values) / n, 2),
            'gold_context_in_top_k_percent': round(100 * sum(x['gold_in_top_k'] for x in values) / n, 2),
            'selected_gold_context_percent': round(100 * sum(x['correct_selected_context'] for x in values) / n, 2),
            'avg_model_calls_per_question': round(sum(x['model_calls'] for x in values) / n, 2),
            'avg_latency_ms_per_question': round(sum(x['elapsed_ms'] for x in values) / n, 2),
            'p95_latency_ms_per_question': round(sorted(x['elapsed_ms'] for x in values)[min(n - 1, math.ceil(.95*n) - 1)], 2),
        }
    return summary


def paired(all_rows, left, right):
    # left is the new method, right is baseline.
    a = b = c = d = 0
    examples_better = []
    examples_worse = []
    for row in all_rows:
        x, y = row['modes'][left]['em'], row['modes'][right]['em']
        if x and y:
            a += 1
        elif x and not y:
            b += 1
            examples_better.append(row['id'])
        elif y and not x:
            c += 1
            examples_worse.append(row['id'])
        else:
            d += 1
    return {'new': left, 'baseline': right, 'both_correct': a,
            'new_only_correct': b, 'baseline_only_correct': c,
            'both_wrong': d, 'net_correct_questions': b-c,
            'examples_new_better': examples_better[:20],
            'examples_new_worse': examples_worse[:20]}


def main():
    p = argparse.ArgumentParser(description='WikiChatbot reproducible QA comparison with BM25 and TF-IDF Top-3')
    p.add_argument('--data', default='data/KorQuAD_v1.0_dev.json')
    p.add_argument('--retrieval', default='results/retrieval_article_bm25.json')
    p.add_argument('--model', default='sangrimlee/bert-base-multilingual-cased-korquad')
    p.add_argument('--modes', default='gold,tfidf,bm25,tfidf_top3,bm25_top3',
                   help='comma-separated from gold,count,tfidf,bm25,tfidf_top3,bm25_top3')
    p.add_argument('--sample', type=int, default=200, help='random question sample size; 0 = full set')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--output', default='results/qa_article_v4_200.json')
    args = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering

    paras, questions = load_corpus(args.data)
    if args.sample:
        if not 1 <= args.sample <= len(questions):
            p.error(f'--sample must be in range 1..{len(questions)}')
        questions = random.Random(args.seed).sample(questions, args.sample)
    retrieval_data = json.loads(Path(args.retrieval).read_text(encoding='utf-8'))
    if retrieval_data['summary']['scope'] != 'article':
        p.error('Use article-scoped retrieval rankings for a comparable experiment')
    ranking = {row['id']: row['rankings'] for row in retrieval_data['rankings']}
    allowed = {'gold', 'count', 'tfidf', 'bm25', 'tfidf_top3', 'bm25_top3'}
    modes = [m.strip() for m in args.modes.split(',')]
    if not modes or any(m not in allowed for m in modes) or len(set(modes)) != len(modes):
        p.error(f'--modes must be unique members of {sorted(allowed)}')
    for q in questions:
        if any(m != 'gold' for m in modes) and q['id'] not in ranking:
            p.error(f'Missing retrieval rankings for {q["id"]}')
        for mode in modes:
            if mode != 'gold' and mode.replace('_top3', '') not in ranking[q['id']]:
                p.error(f'No rankings for {mode}; regenerate with evaluate_retrieval_v3.py')
    device_name = args.device
    if args.device == 'auto':
        device_name = ('cuda' if torch.cuda.is_available() else
                       'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
                       else 'cpu')
    device = torch.device(device_name)
    print(f'Loading: {args.model} on {device}; modes={modes}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError('Fast tokenizer required for character offsets')
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device).eval()
    all_rows = []
    for n, q in enumerate(questions, 1):
        ranks = ranking.get(q['id'], {})
        row = {'id': q['id'], 'article_id': q['article_id'],
               'question': q['question'], 'gold_answers': q['answers'], 'modes': {}}
        for mode in modes:
            pids = selected_candidates(q, ranks, mode)
            tic = time.perf_counter()
            candidates = []
            for rank, pid in enumerate(pids, 1):
                answer, score = predict_with_score(model, tokenizer, device, q['question'], paras[pid]['context'])
                candidates.append({'prediction': answer, 'score': score, 'pid': pid, 'rank': rank})
            elapsed_ms = 1000 * (time.perf_counter() - tic)
            # Select highest raw reader span score, not the highest retrieval score.
            best = max(candidates, key=lambda c: c['score'])
            em = max(em_f1(best['prediction'], ref)[0] for ref in q['answers'])
            f1 = max(em_f1(best['prediction'], ref)[1] for ref in q['answers'])
            row['modes'][mode] = {
                'prediction': best['prediction'], 'em': em, 'f1': f1,
                'selected_pid': best['pid'], 'selected_candidate_rank': best['rank'],
                'raw_span_score': best['score'],
                'candidate_pids': pids, 'model_calls': len(pids),
                'gold_in_top_k': bool(q['pid'] in pids),
                'correct_selected_context': bool(best['pid'] == q['pid']),
                'elapsed_ms': round(elapsed_ms, 2),
                'all_candidates': candidates if mode.endswith('_top3') else [],
            }
        all_rows.append(row)
        if n % 10 == 0 or n == len(questions):
            print(f'Progress {n}/{len(questions)}', flush=True)
    summary = {
        'model': args.model, 'question_count': len(questions),
        'article_count': len(set(q['article_id'] for q in questions)),
        'sample_seed': args.seed if args.sample else None,
        'retrieval_scope': retrieval_data['summary']['scope'],
        'device': str(device), 'results': result_summary(all_rows, modes),
        'paired_comparisons': {},
        'note': 'Public checkpoint; not original. Approximate whitespace EM/F1; not official KorQuAD. Top3 uses uncalibrated max raw span logits; do not assume top3 always improves.'
    }
    for new, base in [('tfidf', 'count'), ('bm25', 'tfidf'),
                      ('tfidf_top3', 'tfidf'), ('bm25_top3', 'bm25'),
                      ('bm25_top3', 'tfidf_top3')]:
        if new in modes and base in modes:
            summary['paired_comparisons'][f'{new}_vs_{base}'] = paired(all_rows, new, base)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'summary': summary, 'details': all_rows}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved:', output)


if __name__ == '__main__':
    main()
