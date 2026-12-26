# distill-rank

Does a small reranker learn better by trying its own rankings, graded by a
teacher, than by copying the teacher? This project tests that claim from
[On-Policy Distillation Meets Off-Policy GRPO](https://arxiv.org/abs/2609.01947)
(Prabhakar, Pan and Ankisettipalli, 2026), then checks whether better ranking
gives better RAG answers.

## In short

- **The claim holds in part.** Learning from its own rankings (on-policy GRPO) beats learning from the
  teacher's rankings (off-policy GRPO) on the main test and in search, at two student sizes. It never
  clearly beats simply copying the teacher's scores (offline distillation) in those tests or in RAG.
- **A small student is much faster.** The 1B ranks 100 passages in 1.05 seconds, against 4.44 for its
  4B teacher, with 38% of the memory. It scores 0.499 on the main test, against 0.551.
- **Better ranking does not always mean better answers.** Reranking clearly helps RAG on Natural
  Questions but not on HotpotQA, and our training did not clearly improve answers.
- **Half the size, about the same ranking.** 8-bit copies change no score by more than 0.002.
- **Not everything reproduces.** The paper's validation scores for its 1B models do. Its MAIR-11 scores do not, and
  the authors' own script agrees with ours.

![Paper and our scores](figures/day1_paper_vs_ours.png)

## Download the models

Both were trained with offline distillation, seed 0. They are shared for non-commercial research and learning.

- [Llama-DistillRank-1B](https://huggingface.co/SarveshHalbe/Llama-DistillRank-1B)
- [DistillRank-0.4B](https://huggingface.co/SarveshHalbe/DistillRank-0.4B)

## Reproducing the paper's scores (nDCG@6)

| Model | Validation, paper | Validation, ours | MAIR-11, paper | MAIR-11, ours |
| --- | --- | --- | --- | --- |
| Original 1B | 0.6972 | 0.6982 | 0.7119 | 0.8949 |
| The paper's trained 1B | 0.7624 | 0.7627 | 0.7670 | 0.9189 |

- In the released MAIR-11 files, every wrong passage is a random filler. This may explain the
  higher scores, but it is not proven.
- The main test for our own models is a harder MAIR-11, with wrong passages from BM25 search.
  It was chosen before any of them was scored. The released version is reported beside it.
- The release cuts the teacher's finished prompt at 512 tokens. We shorten the passage instead,
  which raises the public teacher from 0.868 to 0.962 on MAIR-11.

![Teacher scores with two ways of shortening](figures/day1_teacher_truncation.png)

### The four methods, three seeds each (nDCG@6, ties averaged)

| Method | Learns from | Validation | MAIR-11 | Harder MAIR-11 (main test) |
| --- | --- | --- | --- | --- |
| Original 1B | nothing | 0.697 | 0.894 | 0.452 |
| SFT | labels | 0.814 | 0.893 | 0.418 |
| Off-policy GRPO | the teacher's grades of the teacher's rankings | 0.796 | 0.900 | 0.437 (0.446 in float32) |
| On-policy GRPO | the teacher's grades of its own rankings | 0.770 | 0.934 | 0.493 |
| Offline distillation | the teacher's scores | 0.766 | 0.943 | 0.499 |

![Lead of each method over the untrained model](figures/methods_three_seeds.png)

| Difference on the main test | Average | 95% interval |
| --- | --- | --- |
| On-policy minus offline distillation | -0.005 | -0.013 to 0.002, too close to call |
| On-policy minus off-policy (float32) | +0.047 | 0.035 to 0.060 |
| On-policy minus SFT | +0.075 | 0.060 to 0.091 |

- The paper's claim holds in part. On-policy beats off-policy with every seed. It does not beat
  offline distillation, which is slightly ahead on the released MAIR-11 (0.009, 0.005 to 0.014).
- This does not show the paper is wrong. We train on 30,000 questions in full precision, and our
  MAIR-11 scores differ from the paper's.
- The off-policy, offline and SFT losses are our own, because the release has only on-policy code.
- SFT gains most on validation and ends below the original model on the main test.
- The order of the bottom two is less certain: SFT ranges from 0.405 to 0.434 between seeds.
- The intervals cover luck in the questions, not in training. Three seeds is still few.
- Off-policy scores grew to about +95 or -95, where bf16 rounding makes many ties. The released
  scoring code keeps tied passages in the listed order, which flatters this method. We report ties
  averaged over every order, a choice made after seeing the first results. Float32 scoring leaves
  few ties, so the off-policy comparison uses it.

### A smaller student: 0.4B (three seeds, nDCG@6, ties averaged)

The same recipe on [mxbai-rerank-large-v1](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v1),
with three of the four methods.

| Method | Validation | MAIR-11 | Harder MAIR-11 (main test) |
| --- | --- | --- | --- |
| Original 0.4B | 0.701 | 0.865 | 0.335 |
| Off-policy GRPO | 0.759 | 0.845 | 0.373 (0.378 in float32) |
| On-policy GRPO | 0.772 | 0.934 | 0.480 |
| Offline distillation | 0.769 | 0.946 | 0.490 |

![Main-test scores for both student sizes](figures/student_sizes.png)

- With offline distillation, the 0.4B student is too close to the 1B to call: -0.008
  (-0.023 to 0.006). It is slightly behind with every seed.
- On-policy beats off-policy again, by 0.102 (0.087 to 0.118), twice the gap at 1B.
- On-policy is slightly behind offline distillation: -0.011 (-0.019 to -0.003). Nearly all of it
  comes from ArguAna, where the right passage argues against the question. On the other ten
  datasets the gap is -0.001 (-0.007 to 0.006). This split was made after seeing the results.
- The two students are different designs, so size is not the only thing that differs.

### More training data (1B, nDCG@6, ties averaged)

| Method | Questions | Validation | MAIR-11 | Harder MAIR-11 (main test) |
| --- | --- | --- | --- | --- |
| On-policy GRPO | 30,000, three seeds | 0.770 | 0.934 | 0.493 |
| On-policy GRPO | 88,755, one run | 0.766 | 0.941 | 0.497 |
| Offline distillation | 30,000, three seeds | 0.766 | 0.943 | 0.499 |
| Offline distillation | 88,755, one run | 0.763 | 0.946 | 0.500 |

- Three times more data made no clear difference on the main test: +0.003 (-0.003 to 0.010) for
  on-policy and +0.001 (-0.005 to 0.008) for offline distillation.
- The two full-size models are too close to call on the main test.
- One full-size run per method cannot show a small effect.

### Can a model rank without the question?

A reranker should need the question. We hid it and scored the same lists again (seed 0).

![Scores with the question hidden](figures/hidden_question.png)

- SFT scores 0.688 on validation without the question. Random order scores 0.515 and the original
  model 0.545. The rule, set before the test, was that SFT must be clearly above both the original
  model and offline distillation (0.611).
- In four of the validation sources, 5,036 of 9,861 questions, SFT is almost perfect (0.999 or
  more) without the question. At most 2.4% of those passages appear word for word in training.
- Offline distillation and on-policy GRPO picked up about half as much of this shortcut.
- On the main test, no model beats random order without the question. This makes it the fairer test.
- This does not prove that the shortcut is the only reason SFT does badly on the main test.

### First training runs: full precision or bf16?

On-policy GRPO, seed 0, 30,000 questions. Only the number format of the stored weights differs.

| Test (nDCG@6) | Original 1B | Paper's trained 1B | Ours, full precision | Ours, bf16 |
| --- | --- | --- | --- | --- |
| Validation | 0.698 | 0.763 | 0.772 | 0.758 |
| MAIR-11, as released | 0.895 | 0.919 | 0.933 | 0.917 |
| Harder MAIR-11 (main test) | 0.452 | 0.473 | 0.490 | 0.472 |

- The release trains in bf16. At its learning rate, most updates round away: 2% of the weights
  changed, against 33% in full precision.
- All methods therefore train in full precision. The rule was set before the scores were known.
- On the main test, training in full precision adds 0.038 (95% interval 0.024 to 0.053). BM25
  keyword search scores 0.464 there.
- The paper's released model differs from the original in 2.4% of its weights, close to our bf16
  run, and scores about the same on the main test. Rounding may have held it back too. This is not
  proven, because its teacher and training data also differ from ours.
- The 4B teacher scores 0.553 on the main test (0.551 with ties averaged), so the student has room
  to improve.
- This is one run each. The intervals below cover luck in the questions, not in training.

![Full precision's lead over bf16](figures/precision.png)

### Search tests: BM25 top 100, reranked (nDCG@10)

| Model | TREC DL 2019 | TREC DL 2020 | Natural Questions | HotpotQA |
| --- | --- | --- | --- | --- |
| BM25 | 0.506 | 0.480 | 0.299 | 0.651 |
| Original 1B | 0.657 | 0.601 | 0.526 | 0.754 |
| Paper's trained 1B | 0.683 | 0.616 | 0.553 | 0.768 |
| mxbai-rerank-large-v1, 0.4B | 0.718 | 0.698 | 0.543 | 0.723 |
| ZeRank-2, 4B (teacher) | 0.751 | 0.716 | 0.559 | 0.715 |
| Qwen3-Reranker-4B | 0.741 | 0.694 | 0.587 | 0.797 |

- BM25 and Qwen3-Reranker-4B match [published TREC DL scores](https://arxiv.org/abs/2610.42128)
  (0.735 and 0.690 for Qwen3) within 0.01.
- The teacher is weaker than the original 1B on HotpotQA, where questions need two passages.
- This table keeps tied passages in the listed order. Averaging ties changes the scores of the two
  original students and the teacher by at most 0.001.

Our trained models on the same sets, average of three seeds:

| Model | TREC DL 2019 | TREC DL 2020 | Natural Questions | HotpotQA |
| --- | --- | --- | --- | --- |
| 1B, offline distillation | 0.709 | 0.679 | 0.557 | 0.744 |
| 1B, on-policy GRPO | 0.682 | 0.616 | 0.553 | 0.745 |
| 1B, SFT | 0.556 | 0.497 | 0.481 | 0.752 |
| 1B, off-policy GRPO (float32 scores) | 0.448 | 0.416 | 0.398 | 0.663 |
| 0.4B, offline distillation | 0.712 | 0.701 | 0.552 | 0.743 |
| 0.4B, on-policy GRPO | 0.724 | 0.699 | 0.555 | 0.743 |
| 0.4B, off-policy GRPO (float32 scores) | 0.695 | 0.655 | 0.472 | 0.667 |

![Search scores for both sizes](figures/search_three_seeds.png)

- At 1B, offline distillation is clearly ahead of on-policy GRPO on both TREC sets, by 0.027 and
  0.063. The other two sets, and all four at 0.4B, are too close to call.
- On-policy GRPO clearly beats off-policy GRPO on every set at both sizes. Scoring off-policy in
  float32 to break ties barely changes this.
- Training adds about 0.02 on HotpotQA to the 0.4B model and little elsewhere.
- Intervals cover the choice of questions, not training luck. The TREC sets have 43 and 54 questions.

### RAG: do better rankings give better answers? (F1, 500 questions per set)

Each reranker picks its top 5 passages and Qwen3-1.7B answers from them. Trained students are
averages of three seeds. Off-policy GRPO uses float32 scores.

| Passages from | Natural Questions | HotpotQA |
| --- | --- | --- |
| Nothing (no passages) | 0.151 | 0.192 |
| BM25 | 0.412 | 0.413 |
| 1B, original | 0.507 | 0.429 |
| 1B, offline distillation | 0.524 | 0.414 |
| 1B, on-policy GRPO | 0.527 | 0.406 |
| 1B, off-policy GRPO | 0.477 | 0.404 |
| 1B, SFT | 0.469 | 0.431 |
| 1B, paper's model | 0.519 | 0.413 |
| 0.4B, original | 0.527 | 0.399 |
| 0.4B, offline distillation | 0.529 | 0.409 |
| 0.4B, on-policy GRPO | 0.535 | 0.418 |
| 0.4B, off-policy GRPO | 0.514 | 0.406 |
| ZeRank-2, 4B (teacher) | 0.558 | 0.411 |
| Qwen3-Reranker-4B | 0.548 | 0.432 |
| Right passages first | 0.541 | 0.468 |

![Ranking quality against answer quality](figures/rag_answers.png)

- On Natural Questions, reranking clearly beats BM25. The 1B offline model gains 0.112 (0.075 to 0.151).
- No trained student clearly beats its own original model on answers, on either set.
- Offline distillation and on-policy GRPO are level. At 1B, SFT and off-policy GRPO are clearly worse
  than the original model on Natural Questions.
- On HotpotQA, no reranker we compared with BM25 clearly beats it. Right passages first does, by 0.056
  (0.029 to 0.083), so there was room to gain.
- Limits: one small language model, 500 questions per set, and strict word matching.

### Does the place of the right passage matter?

304 Natural Questions queries where the teacher's top 5 holds exactly one right passage. It moves from
place 1 to place 5, and the other four keep their order.

| Right passage at | F1 | Change from place 1 (95% interval) |
| --- | --- | --- |
| Place 1 | 0.649 | |
| Place 2 | 0.611 | -0.038 (-0.070 to -0.006) |
| Place 3 | 0.595 | -0.054 (-0.089 to -0.021) |
| Place 4 | 0.600 | -0.049 (-0.086 to -0.013) |
| Place 5 | 0.591 | -0.058 (-0.095 to -0.022) |
| Removed | 0.418 | -0.231 (-0.278 to -0.184) |

![Change in answer quality by place](figures/rag_position.png)

- Answers are clearly best when the right passage comes first. We had expected little difference.
- Having the passage at all matters about four times more than moving it from first to fifth.
- One small language model and one question set. A larger model may care less about the order.

### Speed (seconds per question, one at a time, RTX 4070 Ti)

100 Natural Questions queries for each number of passages, median wait.

| Model | 10 passages | 25 | 50 | 100 | 95th percentile, 100 | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| 0.4B student | 0.08 | 0.27 | 0.56 | 0.84 | 1.06 | 3.3 GB |
| 1B student | 0.10 | 0.34 | 0.64 | 1.05 | 1.24 | 3.6 GB |
| ZeRank-2, 4B (teacher) | 0.46 | 1.46 | 2.66 | 4.44 | 5.02 | 9.4 GB |
| Qwen3-Reranker-4B | 0.56 | 1.68 | 2.89 | 4.96 | 5.45 | 9.4 GB |

![Waiting time, and quality against waiting time](figures/speed.png)

- The 1B student is about 4 times faster than its teacher and uses about 38% of the memory. On the
  main test it scores 0.499 with offline distillation, against 0.551 for the teacher (ties averaged).
- The 0.4B student is only about 1.25 times faster than the 1B. The two have different designs. A
  second timing gave the same result.

### Compression: 8-bit copies of the students

| Model (offline distillation, seed 0) | File | Peak GPU memory | 10 passages | 100 passages | Main test |
| --- | --- | --- | --- | --- | --- |
| 1B | 2.47 GB | 3.56 GB | 0.103 s | 1.052 s | 0.4945 |
| 1B, 8-bit | 1.24 GB | 2.33 GB | 0.120 s | 1.086 s | 0.4961 |
| 0.4B | 0.87 GB | 3.27 GB | 0.078 s | 0.838 s | 0.4917 |
| 0.4B, 8-bit | 0.44 GB | 2.84 GB | 0.082 s | 0.851 s | 0.4906 |

![Change in score after compression](figures/compressed.png)

- The copies are half the size and change no score by more than 0.002 on seven tests.
- The rule, set before the results, was "no clear loss if the interval includes 0". The 1B passes on
  all seven tests. The 0.4B passes on six and loses 0.0012 (0.0001 to 0.0025) on TREC DL 2019.
- They save GPU memory but not time, because the weights are turned back into 16 bits for the maths.
- One trained model per size.

Make a copy with `python scripts/compress_model.py --model MODEL --out FOLDER`. It works with every
script here that loads a student.

## First check: reproduce the paper's published scores

```bash
bash scripts/check_machine.sh
bash scripts/download_day1.sh
python -m pytest -q tests
python scripts/score_model.py --kind student --model nvidia/llama-nemotron-rerank-1b-v2 --name base-1b
python scripts/score_model.py --kind student --model anonymousauthor01/instruction_following_reranker --name paper-1b
python scripts/score_model.py --kind teacher --model zeroentropy/zerank-2 --name zerank-2
python scripts/compare_known.py
python scripts/probe_training.py
```

## Run each experiment

Each step has one command. Run them from the repo folder, on a machine with a 12 GB GPU.

```bash
# Teacher scores for the 30,000 training questions (leave out --first-only for all 88,755)
python scripts/score_teacher.py --truncation doc --first-only --output runs/teacher/train-doc.jsonl

# Train one method with one seed: sft, offline_kd, off_policy_grpo or on_policy_grpo
python scripts/train.py --method offline_kd --seed 0 \
  --teacher-scores runs/teacher/train-doc.jsonl --out runs/core/offline_kd-seed0

# Search data. It runs in its own environment, from requirements-search.txt
python scripts/prepare_top100.py

# Score a trained model on every test
python scripts/score_model.py --kind student --model runs/core/offline_kd-seed0/model \
  --name offline_kd-s0 --sets validation mair11 mair11-hard dl19 dl20 nq hotpotqa

# Compare two models question by question
python scripts/compare_models.py --a on_policy_grpo-s0 --b offline_kd-s0

# RAG answers. Then average several seeds and compare them with BM25
python scripts/rag_answer.py --llm Qwen/Qwen3-1.7B --rerankers offline_kd-s0 offline_kd-s1 offline_kd-s2
python scripts/average_rag.py --a offline_kd-s0 offline_kd-s1 offline_kd-s2 --b bm25

# The passage-position test (needs the teacher's scores), and speed
python scripts/rag_position.py --llm Qwen/Qwen3-1.7B --scores-of zerank-2-doc
python scripts/measure_speed.py --kind student --model runs/core/offline_kd-seed0/model --name 1b
```

- 0.4B student: add `--model mixedbread-ai/mxbai-rerank-large-v1` to `train.py`.
- Full-size runs: add `--questions 0` to `train.py`.
- Hidden question: add `--hide-question` to `score_model.py`, with a new name.
- Finer scores: add `--dtype fp32` to `score_model.py`, with a new name.
- Figures: every `scripts/plot_*.py` draws from `results/` alone.
- Raw files: `results/raw/` holds each model's full report, and `results/logs/` the training log and
  settings of each run. They hold numbers and settings, no dataset text. In the names, `-full` means
  weights stored in full precision, `-all` means trained on all 88,755 questions and `-v2` is the
  main seed 0 run of on-policy GRPO. `parameters` is too low for the 8-bit copies, because their
  compressed weights are not counted.

## What differs from the paper

| Item | Paper | Here |
| --- | --- | --- |
| Teacher | ZeRank-2, improved first with an LLM judge | public ZeRank-2, because the improved one is not released |
| Training questions | 88,755 | 30,000 with the same mix of sources, plus two full-size runs |
| Passes over the data | 3 in the paper, 1 in its code | 1 |
| Seeds | mostly 1 | 3 |
| Stored weights | bf16 | full precision, with bf16 as a check |
| Long texts for the teacher | the finished prompt is cut | the passage is shortened |
| SFT, offline and off-policy code | not released | our own versions |
| Main test | MAIR-11 | a harder MAIR-11, with the released one beside it |

The paper's headline result needs its improved teacher, so it is not reproduced here. Its MAIR-Full
test, other students and some extra experiments are left out for time.

## What did not work

- On-policy GRPO never clearly beat offline distillation, on the main test, in search or in RAG.
- Three times more training data gave no clear gain on the main test.
- Training did not clearly improve RAG answers over the original models.
- SFT looked best on validation, partly through a shortcut, and ended below the original 1B on the main test.
- The paper's MAIR-11 scores could not be reproduced, even with the authors' own script.

## Try it

```bash
python scripts/serve.py --model runs/core/offline_kd-seed0/model
```

In a second terminal, `python scripts/send_requests.py` sends it 100 real questions and times them.

Open http://127.0.0.1:8000, enter a question and some passages, and see them ranked. `/stats` shows
how long requests take. Each request adds one line to `runs/serve/requests.jsonl` with its time and
size, never its text. The page listens on this machine only.

![The demo page ranking four passages about cooked rice](figures/demo_page.png)

Tested with the 1B offline model on 200 real questions, one after another (RTX 4070 Ti):

| Passages | Median wait | 95th percentile | Failed |
| --- | --- | --- | --- |
| 10 | 0.106 s | 0.184 s | 0 of 100 |
| 100 | 1.056 s | 1.240 s | 0 of 100 |

The service adds under 1% to the model's own time at 100 passages. It has not been tested with many
users at once.

## Credit

The method, data and released model come from the paper's authors. Their code is
[here](https://github.com/vigneshprabhakar1998/emnlp-2026-artifact-release).
The metric and pool rules in this repo follow it, so scores can be compared.
The datasets state no licence, so they are downloaded and not copied here.

## Licence

The code in this repo is under the [MIT licence](LICENSE). The two trained models have their own terms,
listed on their pages. The models and datasets this code downloads keep theirs.
