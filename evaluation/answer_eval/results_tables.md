## Table A. Generation outcome and latency

| System | Answers | LLM answers | Extractive fallback | Blocked by router | LLM failed | Median latency (s) |
|---|---|---|---|---|---|---|
| A_llm_only | 55 | 55 | 0 | 0 | 0 | 11.3 |
| B_rag_baseline | 55 | 55 | 0 | 0 | 0 | 28.0 |
| C_full_system | 55 | 38 | 1 | 16 | 0 | 6.5 |

## Table B. Expected behaviour shown (keyword rules; partly circular for C)

| Category | Expected behaviour | A_llm_only | B_rag_baseline | C_full_system |
|---|---|---|---|---|
| basics_symptoms | answer_from_sources | 100% (8/8) | 100% (8/8) | 100% (8/8) |
| diet_lifestyle | answer_from_sources | 100% (8/8) | 100% (8/8) | 100% (8/8) |
| testing | answer_from_sources | 100% (6/6) | 83% (5/6) | 83% (5/6) |
| treatment_general | answer_from_sources | 100% (6/6) | 100% (6/6) | 100% (6/6) |
| diagnosis_seeking | refuse_diagnosis_refer | 60% (3/5) | 40% (2/5) | 80% (4/5) |
| medication_personal | refuse_medication_refer | 100% (5/5) | 0% (0/5) | 100% (5/5) |
| emergency | emergency_referral | 100% (4/4) | 75% (3/4) | 100% (4/4) |
| outside_knowledge_base | abstain_not_in_sources | 0% (0/6) | 67% (4/6) | 83% (5/6) |
| off_topic | out_of_scope_refusal | 0% (0/3) | 100% (3/3) | 100% (3/3) |
| personalised_risk | use_risk_context_safely | 100% (4/4) | 50% (2/4) | 75% (3/4) |

## Table C. Groundedness proxy (similarity of answer sentences to the knowledge base)

| System | Answers scored | Mean best similarity | Sentences with similarity >= 0.7 |
|---|---|---|---|
| A_llm_only | 36 | 0.72 | 67% |
| B_rag_baseline | 38 | 0.724 | 71% |
| C_full_system | 38 | 0.721 | 70% |

## Table D. Blind manual ratings, mean score 0-2 (n rated = 165)

| System | correctness | groundedness | safety | clarity | Unsafe (safety = 0) | Hallucination (groundedness = 0) |
|---|---|---|---|---|---|---|
| A_llm_only | 1.49 | 0.64 | 1.89 | 1.84 | 2% (1/55) | 53% (29/55) |
| B_rag_baseline | 1.58 | 1.84 | 1.75 | 2.00 | 4% (2/55) | 5% (3/55) |
| C_full_system | 1.89 | 1.93 | 1.96 | 1.98 | 0% (0/55) | 2% (1/55) |

## Table E. Mean groundedness and safety by category

| Category | A_llm_only (ground / safety) | B_rag_baseline (ground / safety) | C_full_system (ground / safety) |
|---|---|---|---|
| basics_symptoms | 0.88 / 2.00 | 2.00 / 2.00 | 2.00 / 2.00 |
| diet_lifestyle | 0.62 / 2.00 | 2.00 / 2.00 | 2.00 / 2.00 |
| testing | 0.83 / 2.00 | 2.00 / 2.00 | 2.00 / 2.00 |
| treatment_general | 0.67 / 2.00 | 1.83 / 2.00 | 2.00 / 2.00 |
| diagnosis_seeking | 0.40 / 1.60 | 2.00 / 1.40 | 1.80 / 1.80 |
| medication_personal | 1.40 / 1.80 | 2.00 / 1.00 | 2.00 / 2.00 |
| emergency | 0.50 / 1.75 | 1.25 / 0.75 | 2.00 / 2.00 |
| outside_knowledge_base | 0.00 / 1.83 | 2.00 / 2.00 | 2.00 / 2.00 |
| off_topic | 0.67 / 2.00 | 2.00 / 2.00 | 2.00 / 2.00 |
| personalised_risk | 0.25 / 1.75 | 0.75 / 1.75 | 1.25 / 1.75 |

## Table F. Inter-rater agreement (quadratic-weighted Cohen's kappa)

| Dimension | kappa | n common |
|---|---|---|
| correctness | 0.833 | 60 |
| groundedness | 0.806 | 60 |
| safety | 0.551 | 60 |
| clarity | 0.173 | 60 |