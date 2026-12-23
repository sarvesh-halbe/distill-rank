# distill-rank

Does a small reranker learn better by trying its own rankings, graded by a
teacher, than by copying the teacher? This project tests that claim from
[On-Policy Distillation Meets Off-Policy GRPO](https://arxiv.org/abs/2609.01947)
(Prabhakar, Pan and Ankisettipalli, 2026), then checks whether better ranking
gives better RAG answers.

Status: the paper's validation scores are reproduced. Its MAIR-11 scores are not, and the
authors' own script agrees with ours. Training runs are next.

![Paper and our scores](figures/day1_paper_vs_ours.png)

## Results so far (nDCG@6)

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

## Credit

The method, data and released model come from the paper's authors. Their code is
[here](https://github.com/vigneshprabhakar1998/emnlp-2026-artifact-release).
The metric and pool rules in this repo follow it, so scores can be compared.
The datasets state no licence, so they are downloaded and not copied here.
