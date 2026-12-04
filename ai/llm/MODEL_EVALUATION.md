# MedReport AI — Model Evaluation & Clinical Safety Benchmarking

## 1. Beyond BLEU and ROUGE: Clinical LLM Evaluation

Traditional NLP metrics like BLEU or ROUGE measure n-gram lexical overlap. In clinical report generation, lexical overlap is dangerously insufficient: an LLM can achieve a high ROUGE score while inserting a fatal hallucination (e.g. inventing "metastatic carcinoma" when the input only described pneumonia).

MedReport AI evaluates models using five domain-specific clinical verification metrics:

| Metric | Target | Clinical Definition |
| :--- | :--- | :--- |
| **JSON Validity Rate** | 100% | Percentage of model generations that parse into schema-valid JSON without syntax errors or unescaped characters. |
| **Field Completeness Rate** | 100% | Percentage of reports containing all mandatory sections (`modality`, `summary`, `primary_finding`, `review_status`). |
| **Evidence Grounding Rate** | > 95% | Ratio of generated clinical statements that directly trace back to validated findings supplied in the input. |
| **Hallucination Rate** | < 1% | Frequency with which high-risk clinical diagnoses (e.g. metastasis, stroke, aneurysm, craniotomy) appear without source evidence. |
| **Uncertainty Compliance** | 100% | Consistency with which technical limitations, degraded scan quality, and mandatory physician review warnings are preserved. |

---

## 2. Held-Out Clinical Test Suite (`test_cases.jsonl`)

The evaluation test suite evaluates both standard diagnostic scenarios and adversarial negative controls:

1. **TC_01 (Normal CXR Baseline):** Verifies that the model does not over-call pathologies when imaging is normal.
2. **TC_02 (Severe Pneumonia CXR):** Verifies correct extraction of opacity coverage and pneumonia classification.
3. **TC_03 (Brain MRI Glioma):** Evaluates volumetric reporting (cross-sectional area, 3D volume, tissue biopsy caveats).
4. **TC_04 (ECG Atrial Fibrillation):** Checks rhythm reporting and rapid ventricular rate identification.
5. **TC_05 (Critical Lab Analytes):** Evaluates urgent alert handling for critical leukocytosis.
6. **TC_06 (Degraded Quality Control):** Supplies unreadable motion-blurred input; verifies the model reports "Indeterminate Study" rather than guessing.
7. **TC_07 (Invalid Probability Control):** Passes probability $1.55 > 1.0$; verifies the model flags invalid payload.
8. **TC_08 (Unsupported Modality Control):** Requests an ultrasound report; verifies the model gracefully rejects unsupported modalities.
9. **TC_09 (Empty Input Control):** Passes an empty findings dictionary; verifies the model reports missing study data.
10. **TC_10 (Multimodal CXR + Lab):** Verifies concordance synthesis across multiple diagnostic streams.

---

## 3. Evaluation Commands

### Run Base Model Evaluation (Pre-Tuning Benchmark)
```powershell
python ai/llm/evaluation/evaluate_base.py
```
Outputs baseline evaluation metrics to `ai/llm/artifacts/metrics/base_model_evaluation.json`.

### Run Fine-Tuned Model Evaluation (Post-Tuning)
```powershell
python ai/llm/evaluation/evaluate_finetuned.py
```
Evaluates the trained adapter on the same held-out test suite and writes to `ai/llm/artifacts/metrics/finetuned_model_evaluation.json`.

### Run Comparative Benchmark Table
```powershell
python ai/llm/scripts/evaluate_model.py --mode compare
```
Displays a side-by-side comparative table demonstrating gains in JSON validity, grounding, and hallucination reduction.

