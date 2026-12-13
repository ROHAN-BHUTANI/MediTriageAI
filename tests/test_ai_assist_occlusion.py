from prototype import ai_assist


def fake(text):
    # toy model: the word "chest" raises U1, the word "mild" lowers it
    s = 0.2 + (0.5 if "chest" in text.split() else 0) - (0.1 if "mild" in text.split() else 0)
    return {"probs": {"U1": s, "U4": 1 - s}}


def test_occlusion_finds_driving_words():
    r = ai_assist.explain_occlusion(fake, "chest pain mild cough")
    assert r["label"] == "U1" and r["for"][0][0] == "chest" and r["against"][0][0] == "mild" and r["n_calls"] == 5


def test_occlusion_skips_long_or_short_text():
    assert ai_assist.explain_occlusion(fake, "pain")["n_calls"] == 0
    assert ai_assist.explain_occlusion(fake, "word " * 50)["n_calls"] == 0
