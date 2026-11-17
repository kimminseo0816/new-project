# Diffusion LM 문법 평가 연구 계획: 요약과 novelty 점검

작성일 2026-11-16 · 대상: "How should we score diffusion LMs on minimal pairs?"

## 한 줄 결론

"대형 diffusion LM을 minimal pair로 평가하고, 채점 방식에 따라 문법 판정이 뒤집히는지 본다"는 틈은 검색 범위 안에서는 아직 비어 있다. 다만 "채점 방식이 결론을 바꾼다"는 일반 명제는 이미 여러 곳에서 보여졌고, 11월 초 DUEL 개정판과 공식 코드 공개로 선점 위험이 올라갔다. 지금의 RQ 두 개만으로는 얇고, 발표에서 뺀 RQ3(언마스킹 순서 분석)를 되살리고 RQ1을 "언제, 왜 갈리는가"로 좁혀야 기여가 선다.

검색으로 "없다"를 증명할 수는 없다. 아래 판정은 2026-11-16 기준 arXiv·ACL Anthology·GitHub 검색 결과에 근거한다.

## 1. 현재 계획 요약

| 항목 | 내용 |
| --- | --- |
| 핵심 질문 | diffusion LM의 문장 확률 계산 방식이 달라지면 문법성 판정이 달라지는가 |
| RQ1 (주) | 채점 방식(ELBO, PLL, DUEL)에 따라 minimal pair 판정이 달라지는가 |
| RQ2 | Qwen2.5-7B에서 출발한 Dream-7B는 문법 지식이 달라졌는가 |
| RQ3 (계획서에는 있고 발표에서는 빠짐) | confidence-first 경로에서 결정적 토큰이 언제 드러나는가, 문법 문장과 비문에서 다른가 |
| 모델 | Dream-7B ↔ Qwen2.5-7B (주), LLaDA-8B (선택, RQ1용), GPT-2·RoBERTa (코드 검증) |
| 데이터 | BLiMP 67 paradigm × 1,000쌍. 주 분석은 토큰 수가 같은 쌍 |
| 채점 6종 | ELBO (K = 32, 128, 쌍 안에서 같은 마스킹 시드), PLL (원본, word-l2r), DUEL (left-to-right, confidence-first) |
| 지표 | paradigm별 정확도, 방식 간 판정 일치율(Cohen's κ), 판정 뒤집힘 비율 |
| 통계 | paradigm별 McNemar + Holm 보정, bootstrap 95% CI |
| 범위 | 추론만. 학습 없음 |

## 2. 선행연구 지도

| 연구 | 한 것 | 내 계획과의 관계 |
| --- | --- | --- |
| [Kauf & Ivanova 2023](https://arxiv.org/abs/2305.10588) | BERT류에서 PLL 변형에 따라 BLiMP 결과가 달라짐을 보임 | RQ1의 직접 선례. "채점 방식이 minimal pair 결론을 바꾼다"는 MLM에서는 이미 알려진 사실 |
| [Kosmopoulou et al. 2025 (BabyLM)](https://aclanthology.org/2025.babylm-main.38.pdf) | 30M급 masked diffusion 모델을 BLiMP로 평가. 채점은 PLL 하나 | "diffusion LM을 BLiMP로 평가"의 첫 사례는 이쪽. 대형 모델도, 채점 비교도 아님 |
| [Bazin et al. 2026](https://arxiv.org/pdf/2609.26539) | 위 소형 diffusion 모델을 BLiMP·PoSH-Bench 비교표에 포함 | 채점 방식 논의 없음. 대형 diffusion LLM 없음 |
| [DUEL (Turok et al., 3월; 11월 개정)](https://arxiv.org/abs/2603.01367), [코드](https://github.com/kuleshov-group/duel) | ELBO 대신 정확우도. 개정판은 LLaDA-8B 객관식 6개 과제에서 DUEL 채점이 ELBO보다 최대 9.7점 높다고 보고. 공식 코드 공개 | **가장 가까운 경쟁.** "대형 diffusion LLM에서 채점 규칙이 결론을 바꾼다"를 객관식 과제로 이미 보임. 문법·minimal pair는 없음 |
| [iLLaDA 2026](https://arxiv.org/pdf/2606.25331) | 객관식 채점 규칙 ablation | 위와 같은 방향. 문법 아님 |
| [Chain-Rule Deviation 2026](https://arxiv.org/abs/2606.00997) | LLaDA-2.1-mini에서 순서에 따라 토큰당 최대 약 0.5 nat 차이 | RQ1의 동기. 판정(쌍 비교)은 다루지 않음 |
| [DiffScore 2026](https://arxiv.org/html/2605.11601) | LLaDA의 ELBO를 요약·번역 품질 평가 지표로 사용 | diffusion LM으로 문장을 "채점"하는 인접 연구. 본문에서 문법 평가는 확인되지 않음 (부록은 일부만 확인) |
| [Lost in Diffusion (Findings ACL 2026)](https://aclanthology.org/2026.findings-acl.882/) | Dream↔Qwen, LLaDA↔Llama 쌍으로 환각을 통제 비교 | RQ2 설계의 선례. 같은 쌍 구도를 문법이 아닌 환각에 씀 |
| [What Gets Unmasked First? 2026](https://arxiv.org/html/2605.31564), [Parallelism and Generation Order 2026](https://arxiv.org/pdf/2601.15593) | LLaDA·Dream의 언마스킹 경로 분석 (생성 과제) | RQ3의 인접 연구. 통제된 문법 위반과 순서의 관계는 다루지 않음 |
| [Diffusion LMs: An Experimental Analysis 2026](https://arxiv.org/abs/2606.19475) | DLM 8종을 추론·코딩·번역 등 8개 벤치마크로 평가 | 문법 평가 없음 (계획서의 1주차 확인 항목, 확인됨) |
| [FreqBLiMP 2026](https://arxiv.org/abs/2609.07153) | Qwen2.5-7B 등 AR 모델의 BLiMP 결과 | Qwen 쪽 기준 수치로 쓸 수 있음 |

## 3. Novelty 판정

| 주장 | 판정 | 이유 |
| --- | --- | --- |
| 대형 사전학습 diffusion LLM(7–8B)의 minimal pair 평가 | **유지 가능** | 찾은 선례는 30M급 소형 모델뿐 |
| "채점 방식이 결론을 바꾼다" 자체 | **새롭지 않음** | MLM에서는 Kauf & Ivanova, diffusion LLM 객관식에서는 DUEL 개정판·iLLaDA가 이미 보임 |
| 채점 방식별 **쌍 단위 판정 뒤집힘**과 현상별 분해 | **유지 가능, 핵심** | 선행연구는 평균 점수나 perplexity만 봄. 어느 문법 현상에서 왜 갈리는지는 아무도 안 봄 |
| 같은 가중치 출발 AR–diffusion 쌍의 문법 비교 | **유지 가능하나 약함** | 쌍 구도 자체는 Lost in Diffusion이 선점. 문법에 적용한 것은 없음. 교란이 커서 강하게 주장하기 어려움 |
| 문법 위반과 언마스킹 순서의 관계 (RQ3) | **유지 가능, 가장 독자적** | AR에는 정의조차 안 되는 질문. 기존 경로 분석은 생성 과제 한정 |
| "첫 체계적 측정" 같은 표현 | **범위를 좁혀야 함** | "대형 masked diffusion LLM의 문법 minimal pair에서"라는 한정이 필요 |

### 선점 위험

- DUEL 공식 코드가 11월 2일에 공개됐고 LLaDA 예제가 들어 있다. 누구든 BLiMP를 며칠 안에 돌릴 수 있다.
- DUEL 저자들이 개정판에서 perplexity를 넘어 객관식 채점으로 확장했다. 다음 확장이 언어학적 평가일 가능성은 있다.
- 대응: 평균 정확도 표만으로는 선점당하면 남는 것이 없다. 쌍 단위 분석과 RQ3처럼 언어학적 설명이 들어가는 부분을 먼저 확보해야 한다.

## 4. RQ 평가

### RQ1: 방향은 맞지만 지금 문장은 답이 예상된다

"달라지는가?"의 답은 선행연구로 보아 "그렇다"일 가능성이 높고, 아니라고 나오면 null이다. 어느 쪽이든 그 자체로는 약하다. 다음처럼 좁히기를 권한다.

- **RQ1a (크기):** 방식 간 판정 뒤집힘은 같은 방식의 시드 간 뒤집힘(노이즈 기준선)보다 얼마나 큰가.
- **RQ1b (조건):** 뒤집힘은 어떤 쌍에 몰리는가. 결정적 토큰의 위치, 허가어와의 거리와 방향, 서브워드 수로 예측되는가.
- **RQ1c (권고):** 어느 방식이 사람 판단(BLiMP 정답)과, 그리고 같은 가중치의 AR 모델(Qwen)과 가장 잘 맞는가. 비용 대비로는 무엇을 기본으로 삼아야 하는가.

RQ1c가 있어야 제목의 "How should we score"에 답이 된다. 지금 설계는 "얼마나 다른가"만 답한다.

### RQ2: 주장 수위를 낮추고 재현 쌍을 추가

- Dream은 diffusion 전환과 함께 추가 학습을 거쳤다. "떨어진 것만 해석" 규칙은 추가 학습이 문법 점수를 올린다는 가정에 기대는데, 이 가정을 뒷받침할 근거가 없다.
- 권고: "diffusion 전환과 함께 나타난 변화의 기술"로 낮춘다. 가능하면 AR에서 diffusion으로 적응시킨 다른 쌍(예: GPT-2에서 적응시킨 DiffuGPT, Gong et al. ICLR 2025)으로 같은 방향이 나오는지 확인한다. GPT-2는 이미 기준선이라 추가 비용이 작다. 가중치 공개 여부는 확인이 필요하다.
- LLaDA는 처음부터 학습한 모델이라 RQ2에는 쓸 수 없다 (현재 계획과 일치).

### RQ3: 되살릴 것

발표에서는 빠졌지만 세 RQ 중 가장 독자적이다. 다만 Dream은 앞쪽 토큰에 높은 confidence를 주는 경향이 보고돼 있어, confidence-first 경로가 left-to-right와 거의 같을 수 있다. 파일럿에서 두 경로의 차이(예: 순위 상관)를 먼저 재고, 차이가 작으면 LLaDA를 RQ3의 주 모델로 올린다.

### RQ 수는 부족한가

지금 발표 버전(RQ1 + RQ2)은 수업 프로젝트로는 충분하다. 논문으로는 부족하다. RQ1은 답이 예상되고 RQ2는 교란이 커서, 둘 다 강한 주장을 받치지 못한다. RQ1을 세 갈래로 좁히고 RQ3를 넣은 구성이면 워크숍(BlackboxNLP)이나 Findings 단편 규모가 된다.

## 5. Contribution 문장 수정안

| 지금 | 수정안 |
| --- | --- |
| diffusion LM을 minimal pair로 평가할 때 점수 방식이 결론을 바꾸는지에 대한 첫 체계적 측정 | 7–8B masked diffusion LLM의 문법 minimal pair에서, 채점 방식 6종의 쌍 단위 판정 불일치를 노이즈 기준선과 분리해 측정하고, 불일치가 몰리는 조건을 밝힌다 |
| 같은 가중치에서 출발한 AR–diffusion 쌍의 문법 지식 통제 비교 | Qwen2.5-7B와 그로부터 적응된 Dream-7B의 현상별 문법 프로필 차이를 기술한다 (원인 분리는 주장하지 않음) |
| 언마스킹 순서가 문법 위반을 반영하는지에 대한 첫 분석 | 통제된 minimal pair에서 결정적 토큰의 언마스킹 순위가 문법성에 따라 달라지는지 본다 |
| (없음) | 사람 판단·AR 모델과의 일치, 계산 비용을 기준으로 한 채점 방식 권고 |

## 6. 계획에 반영할 변경

- **DUEL은 직접 구현하지 말고 공식 코드에서 출발한다.** 규칙(left-to-right, greedy confidence 등)이 구현돼 있다. 공개된 것은 최소 구현이고 예제는 LLaDA뿐이라 Dream 적용은 따로 맞춰야 한다.
- **관련 연구 절에 추가:** DUEL 개정판의 객관식 결과, iLLaDA, DiffScore, Kosmopoulou et al., 경로 분석 두 편.
- **노이즈 기준선을 실험 1번으로.** ELBO를 시드만 바꿔 돌린 뒤집힘 비율이 없으면 방식 간 차이를 주장할 수 없다.
- **confidence-first의 쌍 내 경로 차이.** 두 문장이 다른 경로를 타므로, RQ1의 기본 비교는 경로가 같은 DUEL-L2R로 하고 confidence-first는 따로 해석한다 (계획서의 기존 방침 유지).

## 7. 다음 할 일

- [ ] DUEL 개정판 본문에서 객관식 실험 절을 읽고, 문법·언어학 평가 언급이 없는지 확인
- [ ] DUEL 공식 코드로 LLaDA 예제 재현, Dream 적용 가능 여부 확인
- [ ] 파일럿: paradigm 6개 × 100쌍으로 ELBO 시드 간 뒤집힘과 방식 간 뒤집힘 비교
- [ ] 파일럿: Dream에서 confidence-first와 left-to-right 경로의 차이 측정
- [ ] RQ3를 넣을지 결정 (파일럿 결과에 따라 LLaDA를 주 모델로)
- [ ] DiffuGPT 등 적응 쌍의 가중치 공개 여부 확인
- [ ] 2주 간격으로 arXiv에서 "diffusion" + "BLiMP / minimal pairs" 재검색

## 출처

- [Kauf & Ivanova, A Better Way to Do Masked Language Model Scoring (ACL 2023)](https://arxiv.org/abs/2305.10588)
- [Kosmopoulou et al., Masked Diffusion Language Models with Frequency-Informed Training (BabyLM 2025)](https://aclanthology.org/2025.babylm-main.38.pdf)
- [Bazin et al., A retrospective analysis on the use of LLMs to study infant syntax learning](https://arxiv.org/pdf/2609.26539)
- [Turok et al., DUEL](https://arxiv.org/abs/2603.01367) · [공식 코드](https://github.com/kuleshov-group/duel)
- [Improved Large Language Diffusion Models (iLLaDA)](https://arxiv.org/pdf/2606.25331)
- [Decoding in Order-Agnostic Language Models: Chain-Rule Deviation and Uniform Spreading](https://arxiv.org/abs/2606.00997)
- [DiffScore: Text Evaluation Beyond Autoregressive Likelihood](https://arxiv.org/html/2605.11601)
- [Guo & Tan, Lost in Diffusion (Findings ACL 2026)](https://aclanthology.org/2026.findings-acl.882/)
- [What Gets Unmasked First?](https://arxiv.org/html/2605.31564)
- [Parallelism and Generation Order in Masked Diffusion Language Models](https://arxiv.org/pdf/2601.15593)
- [Bertolani et al., Diffusion Language Models: An Experimental Analysis](https://arxiv.org/abs/2606.19475)
- [FreqBLiMP](https://arxiv.org/abs/2609.07153)
- [Ye et al., Dream 7B](https://arxiv.org/abs/2508.15487)
- [Warstadt et al., BLiMP](https://arxiv.org/abs/1912.00582)
