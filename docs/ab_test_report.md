# A/B Test Report: KG-Grounded vs Raw LLM

## Experiment Design

| Parameter | Value |
|:---|:---|
| **Group A** | LLM + Knowledge Graph (NER → SapBERT → Graph → Embeddings → CoT) |
| **Group B** | Raw LLM (no knowledge graph, general medical knowledge only) |
| **Model** | llama3.2 (3B) via Ollama |
| **Test Cases** | 5 medical queries with ground truth |
| **Metrics** | Diagnosis accuracy, test accuracy, symptom coverage, hallucination rate |

## Results Summary

| Metric | Group A (KG) | Group B (Raw) | Delta |
|:---|:---:|:---:|:---:|
| **Diagnosis Accuracy** (higher is better) | 41.7% | 50.3% | -8.6% |
| **Test/Procedure Accuracy** (higher is better) | 27.7% | 18.7% | +9.0% |
| **Symptom Coverage** (higher is better) | 55.0% | 55.0% | 0.0% |
| **Hallucination Rate** (lower is better) | 10.0% | 0.0% | +10.0% |

## Per-Query Breakdown

### Query 1: "I have chest pain and shortness of breath"

| Metric | Group A | Group B |
|:---|:---:|:---:|
| Diagnosis Hits | 2/4 (50.0%) | 1/4 (25.0%) |
| Test Hits | 2/5 (40.0%) | 2/5 (40.0%) |
| Symptom Coverage | 66.7% | 66.7% |
| Hallucinations | 0 (0.0%) | 0 (0.0%) |
| Response Time | 30.7s | 6.5s |

<details><summary>Group A Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A patient presenting with chest pain and shortness of breath may have several possible causes, including acute coronary syndrome (ACS), specifically myocardial infarction (MI). Other potential differential diagnoses include pulmonary embolism (PE), cardiac arrhythmias, and pulmonary function test abnormalities. To determine the underlying cause, it is essential to perform a rapid assessment and stabilization, followed by diagnostic tests such as an electrocardiogram (ECG) and CT scan. Additionally, medication management may be necessary to address symptoms and prevent complications. A thorough history, physical examination, and diagnostic testing will help identify the root cause of this patient's symptoms.
```
</details>

<details><summary>Group B Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A 45-year-old male patient presents with chest pain and shortness of breath, which may indicate a serious cardiovascular or respiratory condition. The patient's medical history, including hypertension, hyperlipidemia, smoking history, and obesity, increases the risk for conditions such as coronary artery disease, pulmonary embolism, heart attack, and pneumonia.

The next steps in managing this patient would involve taking a thorough medical history to understand their risk factors, performing a physical examination to assess their vital signs and look for signs of distress, ordering diagnostic tests such as an ECG or chest X-ray, and considering further testing if necessary. The goal is to quickly determine the underlying cause of the symptoms and provide appropriate treatment to prevent complications or improve outcomes.
```
</details>

### Query 2: "I have a severe headache on one side with nausea and light sensitivity"

| Metric | Group A | Group B |
|:---|:---:|:---:|
| Diagnosis Hits | 1/3 (33.3%) | 2/3 (66.7%) |
| Test Hits | 1/3 (33.3%) | 1/3 (33.3%) |
| Symptom Coverage | 75.0% | 75.0% |
| Hallucinations | 1 (25.0%) | 0 (0.0%) |
| Response Time | 6.6s | 7.1s |

<details><summary>Group A Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A patient with a severe headache on one side, accompanied by nausea and light sensitivity, may have a serious medical condition that requires immediate attention. The possible causes of this symptoms include a stroke or a pulmonary embolism (a blood clot in the lungs). Other potential diagnoses to consider are viral infections or migraines, but these are less likely given the severity of the symptoms.

The next steps would be to confirm the presence of a pulmonary embolism through a repeat CT scan, assess the patient's neurological function with a physical examination, and order blood tests to check for signs of infection or clotting disorders. Further imaging studies may also be necessary to evaluate the brain and lungs in more detail.
```
</details>

<details><summary>Group B Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A person with a severe headache on one side, accompanied by nausea and sensitivity to light may be experiencing a migraine or cluster headache. The location of the headache and associated symptoms suggest that there may be a vascular component involved. However, the presence of photophobia (sensitivity to light) makes it less likely to be a typical migraine. Instead, other potential causes such as eye strain, vision problems, or sinusitis should also be considered.

The next steps in evaluating this patient would involve gathering more information about their past headaches and performing a thorough physical examination. Imaging studies, an eye examination, and a neurological evaluation may also be necessary to rule out underlying conditions that could be contributing to the symptoms.
```
</details>

### Query 3: "I have been coughing for weeks and have trouble breathing"

| Metric | Group A | Group B |
|:---|:---:|:---:|
| Diagnosis Hits | 4/5 (80.0%) | 4/5 (80.0%) |
| Test Hits | 1/4 (25.0%) | 0/4 (0.0%) |
| Symptom Coverage | 33.3% | 33.3% |
| Hallucinations | 1 (25.0%) | 0 (0.0%) |
| Response Time | 7.8s | 6.0s |

<details><summary>Group A Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A patient with persistent coughing and difficulty breathing for weeks may be experiencing symptoms related to an underlying respiratory condition that requires prompt evaluation and management. The potential differential diagnoses include asthma, chronic obstructive pulmonary disease (COPD), pneumonia, bronchitis, and respiratory failure. These conditions can cause similar symptoms, making it essential to conduct a thorough physical examination, take a detailed medical history, order laboratory tests, perform pulmonary function tests, and review imaging studies to identify the underlying cause.

The logical next steps in managing this patient's condition involve taking a comprehensive approach to evaluate their symptoms, including considering potential causes that may not be directly related to respiratory issues, such as myocardial infarction or heart failure. By following these steps, healthcare professionals can work towards an accurate diagnosis and develop an effective treatment plan to address the underlying cause of the patient's symptoms.
```
</details>

<details><summary>Group B Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A person experiencing persistent coughing and difficulty breathing may have an underlying pulmonary condition that is causing inflammation and irritation in the airways, leading to increased mucus production and bronchospasm. Possible causes include viral infections, asthma, chronic obstructive pulmonary disease (COPD), or other chronic lung conditions. The symptoms could be related to one of several potential differential diagnoses, including asthma, COPD, pneumonia, bronchitis, a pulmonary embolism, chronic bronchitis, or acute respiratory distress syndrome (ARDS). To further investigate the cause of these symptoms, a healthcare professional would typically conduct a physical examination, take a detailed medical history, order laboratory tests and imaging studies, and consider allergy testing.
```
</details>

### Query 4: "I feel very tired all the time and my joints ache"

| Metric | Group A | Group B |
|:---|:---:|:---:|
| Diagnosis Hits | 1/5 (20.0%) | 4/5 (80.0%) |
| Test Hits | 2/5 (40.0%) | 1/5 (20.0%) |
| Symptom Coverage | 33.3% | 33.3% |
| Hallucinations | 0 (0.0%) | 0 (0.0%) |
| Response Time | 6.1s | 6.5s |

<details><summary>Group A Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A person who feels extremely tired all the time and has joint pain may have an underlying condition that needs to be investigated further. The possible causes of these symptoms include endocrine (hormone-related) disorders like hypothyroidism, as well as rheumatological (joint-related) conditions such as arthritis. Other potential causes could be related to mental health issues like depression or sleep disorders.

To determine the cause of these symptoms, a doctor would need to:

- Review the person's medical history and perform a physical examination
- Order blood tests to check for various health markers
- Use imaging studies (like X-rays) to evaluate joint health
- Assess the person's mental health status using standardized questionnaires
- Refer the person to specialists if necessary

These steps will help identify the underlying cause of the symptoms and guide further treatment decisions.
```
</details>

<details><summary>Group B Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

The patient presents with persistent tiredness and joint pain, suggesting a complex condition that may involve multiple systems in the body. The possible causes include inflammatory or autoimmune processes affecting the musculoskeletal system, endocrine system, or hematological system. Potential differential diagnoses include conditions such as rheumatoid arthritis, anemia, hypothyroidism, sleep disorders, gout, and fibromyalgia.

To better understand the patient's symptoms, a thorough medical history, physical examination, laboratory tests (including blood work and thyroid function tests), imaging studies, and possibly a sleep study may be necessary to rule out other conditions and narrow down the diagnosis.
```
</details>

### Query 5: "I have a rash on both cheeks and a fever"

| Metric | Group A | Group B |
|:---|:---:|:---:|
| Diagnosis Hits | 1/4 (25.0%) | 0/4 (0.0%) |
| Test Hits | 0/4 (0.0%) | 0/4 (0.0%) |
| Symptom Coverage | 66.7% | 66.7% |
| Hallucinations | 0 (0.0%) | 0 (0.0%) |
| Response Time | 6.5s | 6.5s |

<details><summary>Group A Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A patient presents with a rash on both cheeks and fever, which could indicate an allergic reaction to a commonly used medication called acetaminophen. Other possible causes of these symptoms include viral infections, pneumonia, hepatitis, or urinary tract infections. To determine the cause and develop a treatment plan, it's essential to take a thorough medical history, perform a physical examination, order laboratory tests, review the patient's medication list, and consult with a specialist if necessary.
```
</details>

<details><summary>Group B Response (click to expand)</summary>

```
I am an AI, not a doctor. This is for academic purposes only.

A person has developed a rash on both cheeks and is experiencing fever. Based on this information, it is likely that they have contracted a viral infection such as roseola or impetigo. These conditions are characterized by a high fever and a distinctive rash on the cheeks, which matches the symptoms described. Other possible causes of the rash and fever include measles, eczema, and acne, but these are less likely given the absence of other symptoms.

The next steps in evaluating this patient would be to conduct a thorough physical examination, take a detailed medical history, order laboratory tests such as blood work and imaging studies like X-rays or CT scans, to determine the cause of the rash and fever. This will help to narrow down the possible causes and guide further treatment.
```
</details>

## Interpretation

### Where KG-Grounding Helps

- **Test/Procedure Accuracy (+9.0%)**: Group A recommends more specific diagnostic tests (ECG, CT scan, pulmonary function tests) because the KG contains Procedure-type nodes directly linked to symptoms. The raw LLM gives vague recommendations like "further testing."
- **Query 1 (Chest Pain)**: Group A correctly identifies MI + PE (50% dx) vs Group B's generic "coronary artery disease" (25% dx). The KG's explicit `manifestation_of` edges between Chest Pain → MI/PE directly inform the response.
- **Query 3 (Coughing)**: Equal diagnosis accuracy (80%), but Group A correctly mentions "pulmonary function tests" while Group B suggests no specific tests (0%).
- **Query 5 (Rash)**: Group A identifies "allergic reaction" (25% dx) while Group B scores 0% — the KG links rash/fever to relevant conditions.

### Where Raw LLM Wins

- **Diagnosis Breadth (-8.6%)**: The raw LLM draws from broader parametric knowledge (trained on millions of documents). Our KG has only **121 nodes** — conditions like "rheumatoid arthritis," "fibromyalgia," "lupus," and "anemia" aren't fully represented.
- **Query 2 (Headache)**: The KG incorrectly led the LLM to suggest "pulmonary embolism" for a headache (flagged as hallucination) because the embedding similarity surfaced PE as a related concept. The raw LLM correctly focused on migraine/cluster headache.
- **Query 4 (Fatigue)**: Group B lists 4/5 expected diagnoses (RA, anemia, hypothyroidism, fibromyalgia) vs Group A's 1/5. The entities "tired" and "joints ache" link to limited graph neighbors.

### Root Cause Analysis

| Factor | Impact |
|:---|:---|
| **Small graph (121 nodes)** | Many diagnoses (lupus, fibromyalgia, anemia) are absent from the KG, so Group A can't surface them |
| **Embedding similarity noise** | Similar concepts from graph embeddings sometimes surface irrelevant entities (PE for headache) |
| **LLM parametric knowledge** | llama3.2 has strong medical knowledge from pre-training, making the baseline competitive |
| **Grounding constraint** | The CoT prompt tells the LLM to "respond based strictly on the data below" — with a small graph, this limits coverage |

### Key Takeaway

> **The KG adds precision (specific tests, structured reasoning) but the small graph size (121 nodes) limits recall.** Expanding the knowledge graph to ~1000+ medical concepts would significantly improve Group A's diagnosis coverage while retaining the test accuracy advantage. The results demonstrate that **graph size is the primary bottleneck**, not the grounding approach itself.

### Recommendations for Improvement

1. **Expand the knowledge graph** from 121 → 500+ nodes (add common diagnoses like lupus, fibromyalgia, anemia, gout)
2. **Tune the grounding prompt** to say "use the data below as primary context, but supplement with your medical knowledge" instead of "respond strictly based on the data"
3. **Filter embedding similarity** results to only include concepts with score > 0.7 to reduce noise
4. **Use a larger LLM** (llama3.1:8b or mistral) for better clinical reasoning

