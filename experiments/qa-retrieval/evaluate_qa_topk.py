#!/usr/bin/env python3
"""Compare TF-IDF and BM25 at Top-K for extractive QA, using a common question set.

Input: retrieval_article_bm25.json from evaluate_retrieval_v3.py,
       KorQuAD_v1.0_dev.json and a Hugging Face QA checkpoint.

Use --retrieval-only for a fast offline check (no model downloaded).
The BERT reader's raw span logit sum selects between passages; these are not
calibrated probabilities. Reader inference is cached per (question, passage)
so comparisons across K have the same predictions and minimal redundant work.

Accuracy is approximate (punctuation + whitespace normalization), NOT official
KorQuAD scoring. Article-scoped retrieval assumes the correct article is known.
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
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c.lower()
                            for c in text).split())


def em_f1(pred, ref):
    a, b = normalize(pred), normalize(ref)
    em = int(a == b)
    aa, bb = a.split(), b.split()
    if not aa or not bb:
        return em, float(aa == bb)
    common = sum((Counter(aa) & Counter(bb)).values())
    if common == 0:
        return em, 0.0
    precision, recall = common / len(aa), common / len(bb)
    return em, 2 * precision * recall / (precision + recall)


def predict_with_score(model, tokenizer, device, question, context, max_length=384,
                       stride=128, n_best=20, max_answer_length=30):
    """Reader EXACTLY matches the candidate-scoring logic of evaluate_qa_v4.py."""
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
            for local in range(end - start):
                window = start + local
                valid = {i for i, s in enumerate(seq_ids[window])
                         if s == 1 and offsets[window][i][1] > offsets[window][i][0]}
                top_starts = torch.topk(start_logits[local],
                                        k=min(n_best, len(start_logits[local]))).indices.tolist()
                top_ends = torch.topk(end_logits[local],
                                      k=min(n_best, len(end_logits[local]))).indices.tolist()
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


def summarize(rows, modes):
    result = {}
    for mode in modes:
        values = [row['modes'][mode] for row in rows]
        n = len(values)
        latencies = sorted(x['estimated_elapsed_ms'] for x in values)
        result[mode] = {
            'em_percent': round(100 * sum(x['em'] for x in values) / n, 2),
            'f1_percent': round(100 * sum(x['f1'] for x in values) / n, 2),
            'gold_context_in_top_k_percent': round(100 * sum(x['gold_in_top_k'] for x in values) / n, 2),
            'selected_gold_context_percent': round(100 * sum(x['correct_selected_context'] for x in values) / n, 2),
            'avg_model_calls_per_question': round(sum(x['model_calls'] for x in values) / n, 2),
            'estimated_avg_latency_ms_per_question': round(sum(latencies) / n, 2),
            'estimated_p95_latency_ms_per_question': round(latencies[min(n - 1, math.ceil(.95 * n) - 1)], 2),
        }
    return result


def paired(rows, new, baseline):
    a = b = c = d = 0
    better = []
    worse = []
    for row in rows:
        x, y = row['modes'][new]['em'], row['modes'][baseline]['em']
        if x and y:
            a += 1
        elif x and not y:
            b += 1
            better.append(row['id'])
        elif y and not x:
            c += 1
            worse.append(row['id'])
        else:
            d += 1
    return {
        'new': new, 'baseline': baseline,
        'both_correct': a, 'new_only_correct': b,
        'baseline_only_correct': c, 'both_wrong': d,
        'net_correct_questions': b - c,
        'examples_new_better': better[:20], 'examples_new_worse': worse[:20],
    }


def main():
    p = argparse.ArgumentParser(description='Top-K QA evaluation: TF-IDF vs BM25')
    p.add_argument('--data', default='data/KorQuAD_v1.0_dev.json')
    p.add_argument('--retrieval', default='results/retrieval_article_bm25.json')
    p.add_argument('--model', default='sangrimlee/bert-base-multilingual-cased-korquad')
    p.add_argument('--methods', default='tfidf,bm25', help='tfidf,bm25 or either one')
    p.add_argument('--topks', default='1,2,3,5,10', help='comma-separated positive integers')
    p.add_argument('--sample', type=int, default=200, help='number of random questions; 0 means all')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--output', default='results/qa_article_topk_200.json')
    p.add_argument('--retrieval-only', action='store_true', help='check Recall@K without BERT')
    args = p.parse_args()

    methods = [m.strip() for m in args.methods.split(',')]
    try:
        topks = [int(s.strip()) for s in args.topks.split(',')]
    except ValueError:
        p.error('Invalid --topks; e.g. 1,2,3,5,10')
    if not methods or any(m not in ('tfidf', 'bm25') for m in methods) or len(methods) != len(set(methods)):
        p.error('--methods must be tfidf,bm25 or a subset without duplicates')
    if not topks or min(topks) < 1 or len(topks) != len(set(topks)):
        p.error('--topks must be unique positive integers')
    topks.sort()

    paras, questions = load_corpus(args.data)
    if args.sample:
        if not 1 <= args.sample <= len(questions):
            p.error(f'--sample must be 1..{len(questions)} (or 0 for all)')
        questions = random.Random(args.seed).sample(questions, args.sample)
    ranking_json = json.loads(Path(args.retrieval).read_text(encoding='utf-8'))
    if ranking_json['summary']['scope'] != 'article':
        p.error('Expected article-scoped retrieval rankings')
    ranks = {row['id']: row['rankings'] for row in ranking_json['rankings']}
    modes = [f'{method}_top{k}' for method in methods for k in topks]
    for q in questions:
        if q['id'] not in ranks:
            p.error(f'Missing retrieval ranking for {q["id"]}')
        for method in methods:
            if method not in ranks[q['id']] or not ranks[q['id']][method]:
                p.error(f'No {method} ranking for {q["id"]}')
            if any(not isinstance(pid, int) or not 0 <= pid < len(paras)
                   for pid in ranks[q['id']][method][:max(topks)]):
                p.error(f'Invalid passage ID in ranking for {q["id"]}')

    coverage = {}
    for method in methods:
        coverage[method] = {}
        for k in topks:
            pids = [ranks[q['id']][method][:k] for q in questions]
            recall_n = sum(q['pid'] in ps for q, ps in zip(questions, pids))
            coverage[method][f'top{k}'] = {
                'gold_in_top_k_count': recall_n,
                'recall_at_k_percent': round(100 * recall_n / len(questions), 2),
                'avg_passages_per_question': round(sum(map(len, pids)) / len(questions), 3),
            }
    print('Retrieval Recall@K:', json.dumps(coverage, ensure_ascii=False, indent=2), flush=True)
    if args.retrieval_only:
        return

    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    device_name = args.device
    if args.device == 'auto':
        device_name = ('cuda' if torch.cuda.is_available() else
                       'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
                       else 'cpu')
    device = torch.device(device_name)
    print(f'Loading: {args.model} on {device}; methods={methods}; topks={topks}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError('Fast tokenizer required for character offsets')
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to(device).eval()

    all_rows = []
    for n, q in enumerate(questions, 1):
        ranked = ranks[q['id']]
        cache = {}  # answer and reader latency shared across methods and K; question-local only
        row = {'id': q['id'], 'article_id': q['article_id'],
               'question': q['question'], 'gold_answers': q['answers'], 'modes': {}}
        for method in methods:
            full_pids = ranked[method][:max(topks)]
            for pid in full_pids:
                if pid not in cache:
                    tic = time.perf_counter()
                    prediction, score = predict_with_score(
                        model, tokenizer, device, q['question'], paras[pid]['context'])
                    if device.type == 'mps':
                        torch.mps.synchronize()
                    elif device.type == 'cuda':
                        torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - tic) * 1000
                    cache[pid] = {'prediction': prediction, 'score': score,
                                  'elapsed_ms': elapsed, 'pid': pid}
            for k in topks:
                pids = full_pids[:k]
                # Same raw reader score heuristic as in evaluate_qa_v4.py
                best = max((cache[pid] for pid in pids), key=lambda x: x['score'])
                em = max(em_f1(best['prediction'], ans)[0] for ans in q['answers'])
                f1 = max(em_f1(best['prediction'], ans)[1] for ans in q['answers'])
                mode = f'{method}_top{k}'
                row['modes'][mode] = {
                    'prediction': best['prediction'], 'em': em, 'f1': f1,
                    'selected_pid': best['pid'],
                    'selected_candidate_rank': pids.index(best['pid']) + 1,
                    'raw_span_score': best['score'],
                    'candidate_pids': pids,
                    'model_calls': len(pids),
                    'gold_in_top_k': q['pid'] in pids,
                    'correct_selected_context': best['pid'] == q['pid'],
                    # Sum of per-passage measured inference times; it is not an
                    # independent wall-clock measurement for this K.
                    'estimated_elapsed_ms': round(sum(cache[pid]['elapsed_ms'] for pid in pids), 2),
                }
        all_rows.append(row)
        if n % 10 == 0 or n == len(questions):
            print(f'Progress {n}/{len(questions)}', flush=True)

    comparisons = {}
    for method in methods:
        for small, large in zip(topks[:-1], topks[1:]):
            new, baseline = f'{method}_top{large}', f'{method}_top{small}'
            comparisons[f'{new}_vs_{baseline}'] = paired(all_rows, new, baseline)
    if len(methods) == 2:
        for k in topks:
            new, baseline = f'bm25_top{k}', f'tfidf_top{k}'
            comparisons[f'{new}_vs_{baseline}'] = paired(all_rows, new, baseline)

    summary = {
        'model': args.model,
        'question_count': len(questions),
        'article_count': len({q['article_id'] for q in questions}),
        'sample_seed': args.seed if args.sample else None,
        'retrieval_scope': 'article',
        'device': str(device),
        'topks': topks,
        'methods': methods,
        'retrieval': coverage,
        'results': summarize(all_rows, modes),
        'paired_comparisons': comparisons,
        'notes': [
            'Public checkpoint, not the historical original.',
            'Approximate whitespace EM/F1; not official KorQuAD scoring.',
            'Correct article assumed known; not end-to-end Wikipedia retrieval.',
            'Cross-passage ranking uses UNCALIBRATED max raw start+end logits.',
            'Top-K latency is an ESTIMATE: sum of per-passage model times measured once per question, reusing cache across modes.',
            'Multiple K choices on same 200 questions are exploratory; select final K on a separate held-out set.',
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'details': all_rows}, ensure_ascii=False, indent=2),
                   encoding='utf-8')
    print('FINAL SUMMARY:', json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Saved:', out, flush=True)


if __name__ == '__main__':
    main()
