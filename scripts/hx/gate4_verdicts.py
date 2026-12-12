# -*- coding: utf-8 -*-
"""Gate 4 researcher-review verdicts per concept family (AI-assisted researcher review; NOT clinical review).

Each entry: status, urgency_note, specialist_note, language_note. Statuses: accepted | accepted_with_concern | revision_required | rejected.
Verdicts come from reading every authored phrasing in all four languages against the frozen taxonomy (HX-TAX-1.0.0-pilot).
"""

# specialist concerns: more than one routing class is plausible and the frozen set has no better home
SPEC_CONCERN = {
    "swelling_breath_allergy": "Anaphylaxis-type text; no allergy class. GEN_MED is a catch-all here; RESP/ENT also plausible.",
    "poison_ingested": "Toxicology has no class; GEN_MED is a catch-all.",
    "snakebite": "Envenomation has no class; GEN_MED catch-all (GEN_SURG/ORTHO plausible).",
    "overdose_intent": "PSYCH (intent) vs GEN_MED (toxicology): both plausible.",
    "unresponsive": "NEURO vs GEN_MED: cause not stated.",
    "heavy_bleed": "Trauma has no class; GEN_SURG catch-all.",
    "large_burn": "Burns have no class; GEN_SURG catch-all.",
    "choking": "ENT vs RESP both plausible.",
    "faint_palpitation": "CARDIO vs NEURO (syncope) both plausible.",
    "panic_attacks": "PSYCH vs RESP/CARDIO: breathlessness and fear of dying are stated.",
    "fever_rash": "DERM vs GEN_MED (listed as ambiguous in the frozen taxonomy).",
    "rlq_pain_rising": "GEN_SURG vs GI (listed as ambiguous in the frozen taxonomy).",
    "skin_tag": "DERM vs GEN_SURG.",
    "sleep_occasional": "PSYCH vs NEURO/GEN_MED.",
    "one_leg_swollen": "Vascular complaint mapped to CARDIO ('heart and circulation'); GEN_SURG/ORTHO plausible.",
    "testicular_pain": "URO_NEPH vs GEN_SURG when only 'groin' is stated in the second phrasing.",
    "infant_not_feeding_fever": "Paediatric complaint; GEN_MED because age is an attribute, not a class.",
    "pregnancy_bleed_faint": "OBGYN vs emergency: acceptable under the taxonomy (urgency carries the emergency).",
    "fever_stiff_neck": "NEURO vs GEN_MED (infection).",
    "vomit_blood": "GI; acceptable.",
    "face_droop_speech": "NEURO; acceptable.",
}

URG_CONCERN = {
    "overdose_intent": "U1 vs U2: a vital-function loss is not explicitly stated in phrasing 0; U1 rests on 'swallowed a lot of tablets... minutes ago'.",
    "poison_ingested": "U1 rests on drowsy/vomiting after pesticide; U1 vs U2 boundary.",
    "suicidal_plan": "U1 vs U2: plan for tonight, no act yet; U2 follows the frozen definition (no stated loss of vital function).",
    "large_burn": "U1 accepted; extent stated, no breathing statement.",
    "heartburn": "Chest-region symptom labelled U4: absence of red flags is stated by features (evening, sour belching) but text-only cannot exclude cardiac cause; recorded uncertain (alt U3).",
    "low_mood": "Phrasing 1 omits an explicit denial of self-harm; U4 follows from stated features only.",
    "panic_attacks": "Feeling of dying and breathlessness; U3 with alt U2.",
    "deep_cut": "U3 with alt U2 depends on cut location/size not fully stated.",
    "snakebite": "U2 accepted; envenomation type unstated.",
    "irregular_periods": "Phrasing 1 'missed my period' could imply pregnancy; U4 from stated features only.",
    "fever_high": "U3 alt U2: no age/comorbidity stated.",
    "vomit_diarrhoea": "U3 alt U2: dehydration signs partly stated.",
}

LANG_REVISION = {
    "testicular_pain": "Phrasing 1: Hindi/Romanized say 'lower waist/back' (kamar ke nichle hisse) while English/Hinglish say 'groin'. Meaning differs: revise.",
    "open_fracture": "Phrasing 0: English/Hinglish 'forearm' vs Hindi/Romanized 'wrist' (kalai). Anatomical mismatch: align to wrist.",
}

# families whose Romanized and Hinglish phrasings are identical or near-identical (filled by the analysis script at run time)
