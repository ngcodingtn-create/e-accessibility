# Retrieval evaluation

2026-11-20 13:14 UTC. 22 questions: 19 with an expected procedure, 3 out of scope. Store: Neon (DATABASE_URL is set). Top 5 chunks per question.

A hit is a returned chunk whose `procedure_id` is the expected one. Hit@1 and Hit@3 look at the first one and three chunks. MRR is the average of 1 / (position of the first hit), 0 when there is none in the top 5.

## Questions with an expected procedure

| mode | lang | n | Hit@1 | Hit@3 | MRR |
|---|---|---:|---:|---:|---:|
| lexical | all | 19 | 89.5% | 89.5% | 0.895 |
| lexical | aeb | 5 | 80.0% | 80.0% | 0.800 |
| lexical | aeb-latn | 5 | 100.0% | 100.0% | 1.000 |
| lexical | ar | 4 | 100.0% | 100.0% | 1.000 |
| lexical | fr | 5 | 80.0% | 80.0% | 0.800 |
| dense | all | 19 | 78.9% | 94.7% | 0.861 |
| dense | aeb | 5 | 80.0% | 100.0% | 0.867 |
| dense | aeb-latn | 5 | 60.0% | 80.0% | 0.740 |
| dense | ar | 4 | 75.0% | 100.0% | 0.833 |
| dense | fr | 5 | 100.0% | 100.0% | 1.000 |
| hybrid | all | 19 | 84.2% | 94.7% | 0.895 |
| hybrid | aeb | 5 | 60.0% | 80.0% | 0.700 |
| hybrid | aeb-latn | 5 | 80.0% | 100.0% | 0.900 |
| hybrid | ar | 4 | 100.0% | 100.0% | 1.000 |
| hybrid | fr | 5 | 100.0% | 100.0% | 1.000 |

## Out-of-scope questions

Share of questions the retriever flagged as `below_threshold` (higher is better).

| mode | n | below_threshold |
|---|---:|---:|
| lexical | 3 | 0.0% |
| dense | 3 | 100.0% |
| hybrid | 3 | 100.0% |

## Speed and wrong refusals

Wrong refusals: questions with an expected procedure that were flagged `below_threshold`.

| mode | mean ms | wrong refusals | failed calls |
|---|---:|---:|---:|
| lexical | 384 | 5.3% | 0 |
| dense | 1008 | 5.3% | 0 |
| hybrid | 598 | 5.3% | 0 |

## Questions missed in the top 5

| qid | lang | expected | missed by | question |
|---|---|---|---|---|
| q16 | aeb | khadamet-973100fa7d | lexical, hybrid | شريت كرهبة، كيفاش نبدّل الملكية باسمي؟ |
| q17 | fr | khadamet-973100fa7d | lexical | Comment transférer la propriété d'un véhicule ? |
