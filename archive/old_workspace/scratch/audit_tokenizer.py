"""Tokenizer multilingual audit script."""
import json
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base')

samples = {
    '1. English': 'Patient presents with severe substernal chest pain radiating to the left arm and jaw.',
    '2. Hindi Devanagari': 'मरीज़ को सीने में तेज दर्द है और सांस लेने में तकलीफ हो रही है।',
    '3. Roman Hindi': 'Patient ko seene mein bahut tez dard ho raha hai aur saans lene mein dikkat hai.',
    '4. Hinglish': 'Doctor sahab, mujhe chest pain ho raha hai since kal raat se aur dizziness bhi hai.',
    '5. Mixed English/Hindi': 'Chief Complaint: Severe सीने में दर्द with diaphoresis and nausea.',
    '6. Medical Abbreviations': 'Pt presents w/ c/o SOB, CP, and N/V x 2d. Hx of CAD, HTN, DM2.',
    '7. ASR-like Text': 'patient presents with chest pain radiating to left arm no prior history of myocardial infarction',
    '8. Punctuation-free': 'severe headache fever vomiting photophobia stiff neck since morning',
    '9. Long Clinical Narrative': 'SUBJECTIVE: 54yo male with PMH significant for hypertension, hyperlipidemia, and type 2 diabetes mellitus presents to the ED with acute onset of severe retrosternal crushing chest pressure that began approximately 2 hours prior to arrival while shoveling snow. Pain is 9/10, radiates to left shoulder and jaw, associated with diaphoresis, shortness of breath, and mild nausea. Denies syncope or palpitations. Taken 2 sublingual nitroglycerin tablets without relief. OBJECTIVE: BP 168/94, HR 98, RR 22, SpO2 96% on RA. EKG demonstrates 2mm ST-elevation in leads II, III, and aVF with reciprocal depressions in leads I and aVL consistent with acute inferior STEMI.',
    '10. Negation-heavy Narrative': 'Patient denies any chest pain, denies shortness of breath, no palpitations, no nausea, no vomiting, and denies history of cardiac disease.'
}

results = {}
for name, text in samples.items():
    enc = tokenizer(text, truncation=True, max_length=512, return_tensors='pt')
    tokens = tokenizer.convert_ids_to_tokens(enc['input_ids'][0])
    decoded = tokenizer.decode(enc['input_ids'][0], skip_special_tokens=True)
    results[name] = {
        'input_length_chars': len(text),
        'token_count': len(tokens),
        'special_tokens_start': tokens[0],
        'special_tokens_end': tokens[-1],
        'token_sample': [t.replace('\u2581', '_') for t in tokens[:10]],
        'round_trip_match': (text.strip() == decoded.strip()),
    }

with open('scratch/tokenizer_audit_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("Tokenizer audit complete. Results saved to scratch/tokenizer_audit_results.json")
for k, v in results.items():
    print(f"{k:30s} | Tokens: {v['token_count']:3d} | Match: {v['round_trip_match']}")
