# WikiChatbot 검색 성능 평가 — TF-IDF·BM25·Top-K

이 디렉터리는 **2022 웅진씽크빅 산학협력 WikiChatbot**의 검색·QA 파이프라인을 평가하기 위한 코드와 실험 출력 자료를 포함합니다.

> [전체 기술 보고서](../../docs/qa-retrieval-benchmark.md)

## 평가 조건

- KorQuAD 1.0 dev 5,774문항 / 964 문단 / 140문서
- BERT QA 비교: seed=42로 선택한 200문항, 84개 문서
- `article` 범위 검색(정답 문서를 이미 알고 있는 조건)
- QA 모델: `sangrimlee/bert-base-multilingual-cased-korquad` (공개 Fine-tuned BERT)
- 원래 프로젝트의 모델 가중치가 아닌 공개 체크포인트이며 공식 KorQuAD EM/F1 채점은 아닙니다.

## 1. 설치

저장소 루트에서 실행:

```bash
cd experiments/qa-retrieval
python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
mkdir -p data
cp ../../wiki_chatbot/dataset/dev/KorQuAD_v1.0_dev.json data/
```

`python`/`pip` PATH 문제나 Homebrew PEP 668 오류를 피하기 위해 가상환경 Python을 `./.venv/bin/python`으로 직접 호출합니다. `--break-system-packages`를 사용하지 마세요.

## 2. 검색 순위 평가 (BERT 없이 실행)

배포된 검색 순위 JSON이 이미 있으므로 재계산은 필수가 아닙니다.

```bash
./.venv/bin/python evaluate_qa_topk.py \
  --retrieval results/retrieval_article_bm25.json \
  --sample 200 --seed 42 \
  --methods tfidf,bm25 \
  --topks 1,2,3,5,10 \
  --retrieval-only
```

검색 순위부터 다시 만들려면:

```bash
./.venv/bin/python evaluate_retrieval.py \
  --scope article --output results/retrieval_article.json

./.venv/bin/python evaluate_retrieval_bm25.py \
  --scope article --baseline results/retrieval_article.json \
  --output results/retrieval_article_bm25.json
```

## 3. 전체 QA 평가: 10개 설정 비교

```bash
./.venv/bin/python evaluate_qa_topk.py \
  --retrieval results/retrieval_article_bm25.json \
  --sample 200 \
  --seed 42 \
  --methods tfidf,bm25 \
  --topks 1,2,3,5,10 \
  --output results/qa_article_topk_200.json
```

QA 출력 형식: `{ "summary": {...}, "details": [200개 질문별 데이터] }`. 다음 파일을 분리해 저장합니다.

- `results/qa_article_topk_200_summary.json`: 실제 실행 콘솔의 **전체 요약 및 paired 비교** (본 패키지 포함)
- `results/qa_article_topk_200.json`: 질문별 답변·정오답·선택 문단·후보 스코어 **원본** (Mac에 있으면 `prepare_github_commit.py`가 자동 포함)
- `results/retrieval_article_bm25.json`: 전체 5,774문항의 TF-IDF·BM25 검색 순위 (본 패키지 포함)

## 4. 결과 재현과 정확한 해석

| TF-IDF | Top-1 | Top-2 | Top-3 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|---:|
| EM (%) | 58.0 | 65.5 | 68.0 | **68.5** | 67.5 |
| Recall@K (%) | 78.0 | 91.0 | 95.0 | 96.5 | 98.5 |

| BM25 | Top-1 | Top-2 | Top-3 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|---:|
| EM (%) | 61.5 | 65.5 | 67.5 | 67.5 | 67.5 |
| Recall@K (%) | 83.0 | 91.5 | 95.0 | 97.0 | 98.5 |

**정확도만 보면 TF-IDF Top-5가 최고다.** 하지만 Top-3는 EM이 0.5%p 낮으면서 평균 모델 추론 횟수가 약 36.4% 적다. 추론시간 추정치도 약 35.5% 짧다. 따라서 정확도와 처리 비용의 균형을 고려한 효율적인 후보로 Top-3를 선택했다.

지연시간은 후보 문단별 측정값을 합산한 추정치이며, 실제 서비스 종단 간 응답시간이 아닙니다. 동일 표본을 사용해 K를 선택했으므로 별도의 홀드아웃 검증이 필요합니다.
