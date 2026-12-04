"""
Approved Medical Clinical Practice Guidelines & Reference Standards for RAG Grounding
"""

from typing import Dict, List, Any

CLINICAL_REFERENCE_GUIDELINES: Dict[str, Dict[str, Any]] = {
    "Pneumonia": {
        "guideline": "ATS/IDSA Guidelines for Community-Acquired Pneumonia (CAP)",
        "citation": "Metlay JP, et al. Am J Respir Crit Care Med. 2019;200(7):e45-e67",
        "key_recommendations": [
            "Correlate focal pulmonary consolidation with systemic symptoms (fever, purulent sputum, auscultatory crackles).",
            "Evaluate inflammatory markers (WBC leukocytosis, C-reactive protein, procalcitonin) to confirm active bacterial versus viral pneumonitis.",
            "Assess CURB-65 or Pneumonia Severity Index (PSI) score to determine outpatient versus inpatient management tier."
        ]
    },
    "Cardiomegaly": {
        "guideline": "ACC/AHA/HFSA Heart Failure Management Guidelines",
        "citation": "Heidenreich PA, et al. Circulation. 2022;145(18):e895-e1032",
        "key_recommendations": [
            "An enlarged cardiothoracic silhouette (CTR > 0.50 on PA chest radiograph) warrants formal transthoracic echocardiography (TTE).",
            "Assess left ventricular ejection fraction (LVEF), ventricular wall thickness, and pericardial space for effusion.",
            "Cross-correlate with 12-lead ECG for evidence of left ventricular hypertrophy (Sokolow-Lyon criteria) or rhythm abnormalities."
        ]
    },
    "Atrial Fibrillation": {
        "guideline": "AHA/ACC/ACCP/HRS Guideline for the Management of Atrial Fibrillation",
        "citation": "Joglar JA, et al. Circulation. 2024;149(1):e1-e156",
        "key_recommendations": [
            "Confirm rhythm stability and evaluate hemodynamic status (heart rate control versus rhythm restoration).",
            "Calculate CHA2DS2-VASc score to stratify thromboembolic risk and determine anticoagulation necessity.",
            "Obtain echocardiogram and baseline laboratory testing (thyroid function tests, renal panel, electrolytes)."
        ]
    },
    "Intracranial Lesion / Glioma": {
        "guideline": "NCCN Clinical Practice Guidelines in Oncology: Central Nervous System Cancers",
        "citation": "Nabors LB, et al. J Natl Compr Canc Netw. 2020;18(11):1537-1570",
        "key_recommendations": [
            "Contrast-enhanced multi-sequence MRI (T1, T1+Gd, T2, T2-FLAIR, DWI) is the gold standard for intra-axial lesion characterization.",
            "Evaluate mass effect, midline shift, and peritumoral vasogenic edema; consider corticosteroid therapy (dexamethasone) if symptomatic.",
            "Urgent neurosurgical consultation for stereotactic biopsy or maximal safe surgical resection with molecular neuropathology (IDH, 1p/19q codeletion, MGMT)."
        ]
    },
    "Critical Laboratory Values": {
        "guideline": "Joint Commission National Patient Safety Goals (NPSG) for Critical Laboratory Reporting",
        "citation": "The Joint Commission Standards. Laboratory Accreditation Program. 2023",
        "key_recommendations": [
            "Immediately notify licensed attending physician of critical high/low laboratory results within 60 minutes.",
            "Correlate marked leukocytosis (>20,000 /uL) with clinical signs of sepsis, source of infection, or hematologic etiology.",
            "Severe acute phase elevation (CRP > 30 mg/L) indicates active systemic inflammatory response syndrome (SIRS)."
        ]
    }
}

def retrieve_relevant_guidelines(findings_summary: List[str]) -> List[Dict[str, Any]]:
    """
    RAG retriever: matches detected clinical findings against approved institutional reference guidelines.
    """
    guidelines = []
    text_corpus = " ".join(findings_summary).lower()
    
    for key, val in CLINICAL_REFERENCE_GUIDELINES.items():
        if key.lower() in text_corpus or any(term in text_corpus for term in key.lower().split()):
            guidelines.append({
                "condition": key,
                "guideline": val["guideline"],
                "citation": val["citation"],
                "recommendations": val["key_recommendations"]
            })

    return guidelines

