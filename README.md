# LoRA: Low-Rank Adaptation of Large Language Models 논문 구현 (PyTorch)

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗_Transformers-DistilBERT%20%7C%20GPT--2-FFD21E)
![CI](https://img.shields.io/badge/CI-pytest-2088FF?logo=githubactions&logoColor=white)
![Paper](https://img.shields.io/badge/arXiv-2106.09685-B31B1B)

Hu et al., **"LoRA: Low-Rank Adaptation of Large Language Models"** (ICLR 2022)를 **PEFT 라이브러리 없이 PyTorch로 직접 구현**하고,
DistilBERT/SST-2 감성분류에서 **Full Fine-tuning과 비교**할 수 있는 실험 코드를 작성했습니다.

---

## 1. 논문 요약

### 문제
LLM 전체를 파인튜닝하면 태스크마다 수억~수천억 개 파라미터 사본이 필요하고, 옵티마이저 상태(Adam: 파라미터의 2배)까지 GPU 메모리에 올려야 합니다.

### 핵심 아이디어
사전학습 가중치 $W_0 \in \mathbb{R}^{d \times k}$는 **고정(freeze)** 하고, 업데이트 $\Delta W$를 **저랭크 행렬 두 개의 곱**으로 제한합니다.

$$
h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)
$$

| 포인트 | 내용 |
|---|---|
| **왜 저랭크인가** | 파인튜닝 시 가중치 변화량은 "intrinsic rank"가 낮다는 가설(Aghajanyan et al., 2020). 논문 실험에서도 r=1~8로 충분한 성능 |
| **초기화** | $A$ ~ Kaiming uniform, $B = 0$ → 학습 시작 시 $\Delta W = 0$이라 **사전학습 모델과 완전히 동일한 함수에서 출발** |
| **스케일링 α/r** | r을 바꿔도 학습률을 다시 튜닝하지 않도록 업데이트 크기를 정규화 |
| **추론 지연 0** | 학습 후 $W = W_0 + \frac{\alpha}{r}BA$로 **병합(merge)** 하면 추가 연산이 없음 (Adapter 방식과의 차이) |
| **적용 위치** | 논문은 Transformer self-attention의 $W_q, W_v$에 적용하는 것을 기본으로 함 |
| **파라미터 수** | 레이어당 $d \times k$ → $r \times (d + k)$ (예: 768×768, r=8 → 589,824 → 12,288, **약 2%**) |

## 2. 구현 내용

```
lora/
├── config.py   # LoRAConfig (r, alpha, dropout, target_modules, modules_to_save, bias)
├── layers.py   # LoRALinear: frozen base + A/B, scaling, dropout, merge/unmerge, nn.Linear & GPT-2 Conv1D 지원
├── model.py    # inject_lora / mark_only_lora_trainable / merge_lora / unmerge_lora / count_parameters
└── utils.py    # 어댑터 가중치만 저장·로드 (adapter_model.pt + adapter_config.json)
scripts/
├── train_sst2.py         # DistilBERT SST-2: LoRA vs Full FT (AMP, warmup scheduler, grad clipping)
├── compare_peft.py       # HF PEFT와 학습 파라미터 수 일치 검증 + QLoRA(4-bit NF4) 비교
├── run_rank_ablation.sh  # r ∈ {1,2,4,8,16,64}, target module 조합 ablation
└── summarize_results.py  # results/*.json → Markdown 표
tests/test_lora.py        # 수식/동작 검증 단위 테스트 (CPU)
```

**구현 디테일**
- `LoRALinear.forward`: $W_0x$ + `dropout(x) @ Aᵀ @ Bᵀ · (α/r)` — $\Delta W$를 명시적으로 만들지 않아 연산량 $O(r(d+k))$
- `merge()/unmerge()`: `torch.no_grad()`에서 $W_0$에 $\Delta W$를 더하고 빼며, 중복 병합을 막는 `merged` 상태 관리
- GPT-2의 `Conv1D`(가중치가 `in × out`로 전치 저장)를 자동 감지해 병합 시 $\Delta W^\top$ 적용
- `inject_lora`: `named_modules()`를 순회하며 이름 suffix가 `target_modules`와 일치하는 Linear를 부모 모듈에서 교체, 매칭 실패 시 에러
- 분류 헤드(`pre_classifier`, `classifier`)는 새로 초기화되므로 `modules_to_save`로 전체 학습
- 어댑터 저장 시 `lora_*` 파라미터와 헤드만 저장 → 전체 모델 대비 수 MB 수준

**단위 테스트로 검증한 성질**
1. $B=0$ 초기화 시 출력이 원본 레이어와 **완전히 동일**
2. forward 결과가 닫힌 형태 $W_0x + \frac{\alpha}{r}BAx$와 일치
3. **merge 후 출력 == merge 전 출력**, unmerge 시 원본 가중치 복원 (Linear / Conv1D 모두)
4. `mark_only_lora_trainable` 후 학습 파라미터는 `lora_*`뿐이며 개수 = 레이어 수 × r × (in + out)
5. backward 시 gradient가 어댑터에만 흐름
6. 어댑터 save → load 후 출력 동일

## 3. 실행 방법

```bash
pip install -r requirements.txt
pytest                                                     # 단위 테스트

python scripts/train_sst2.py --mode full --lr 2e-5         # Full fine-tuning
python scripts/train_sst2.py --mode lora --r 8 --alpha 16  # LoRA (q_lin, v_lin)
bash scripts/run_rank_ablation.sh                          # rank ablation 전체
python scripts/summarize_results.py                        # 결과 표 생성

python scripts/compare_peft.py                             # PEFT 대비 파라미터 수 검증
python scripts/compare_peft.py --model gpt2 --qlora        # QLoRA (CUDA 필요)
```

빠르게 확인하려면 `--max-train-samples 2000 --epochs 1`을 붙이면 됩니다.

## 4. 실험 설계

- 모델/데이터: `distilbert-base-uncased` / GLUE SST-2 (validation 872문장으로 평가)
- 공통: AdamW, linear warmup 6%, batch 32, max_len 128, 3 epochs, seed 42, fp16 AMP(GPU)
- 측정: 학습 파라미터 수·비율, 검증 정확도, 학습 시간, GPU 최대 메모리, 어댑터 크기, merge 전/후 추론 시간

| Run | Target modules | r | α | 학습 파라미터 | 비율 | Val Acc | 학습 시간 | Peak Mem | 어댑터 크기 |
|---|---|---|---|---|---|---|---|---|---|
| Full FT | 전체 | - | - | 직접 실행 후 기록 | 100% | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 | - |
| LoRA | q, v | 1 | 2 | 직접 실행 후 기록 | | 직접 실행 후 기록 | | | |
| LoRA | q, v | 4 | 8 | 직접 실행 후 기록 | | 직접 실행 후 기록 | | | |
| LoRA | q, v | 8 | 16 | 직접 실행 후 기록 | | 직접 실행 후 기록 | | | |
| LoRA | q, v | 64 | 128 | 직접 실행 후 기록 | | 직접 실행 후 기록 | | | |
| LoRA | q, k, v, o | 8 | 16 | 직접 실행 후 기록 | | 직접 실행 후 기록 | | | |

> 표의 수치는 실행 환경(GPU, 라이브러리 버전)에 따라 달라지므로 임의로 채우지 않았습니다. `scripts/summarize_results.py` 출력으로 갱신합니다.

**확인하려는 질문**
1. 학습 파라미터를 1% 내외로 줄여도 Full FT와 비슷한 정확도를 얻는가?
2. rank r을 키우면 성능이 계속 오르는가, 아니면 작은 r에서 포화되는가? (논문 §7.2)
3. $W_q, W_v$만 적용하는 것과 모든 attention projection에 적용하는 것의 차이는?
4. merge 후 정확도가 동일하고 추론 시간이 base 모델과 같은가?

## 5. References

- Hu, E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Dettmers, T. et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Aghajanyan, A. et al. *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* 2020
- [microsoft/LoRA](https://github.com/microsoft/LoRA), [huggingface/peft](https://github.com/huggingface/peft)
