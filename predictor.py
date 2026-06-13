import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Model — lazy loaded saat pertama kali hybrid_predict() dipanggil
# ---------------------------------------------------------------------------
_MODEL_PATH = Path(__file__).parent / 'model.pkl'
_model = None

def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(_MODEL_PATH)
    return _model

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
FEATURE_COLS = [f'G{i}' for i in range(1, 14)]

LABEL_MAP   = {'Tidak Depresi': 0, 'Ringan': 1, 'Sedang': 2, 'Berat': 3}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}
CLASS_LABELS = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]

CF_PAKAR = {
    'G1': 1.0,
    'G2': 1.0,
    'G3': 1.0,
    'G4': 0.6,
    'G5': 0.8,
    'G6': 0.6,
    'G7': 0.8,
    'G8': 0.8,
    'G9': 0.6,
    'G10': 0.6,
    'G11': 1.0,
    'G12': 0.6,
    'G13': 0.8,
}

CF_USER_MAP = {
    'Tidak':             0.0,
    'Mungkin':           0.4,
    'Kemungkinan Besar': 0.6,
    'Hampir Pasti':      0.8,
    'Pasti':             1.0,
}

GEJALA_UTAMA   = {'G1', 'G2', 'G3'}
GEJALA_LAINNYA = {'G4', 'G5', 'G6', 'G7', 'G8', 'G9', 'G10', 'G11', 'G12', 'G13'}

GEJALA_NAMA = {
    'G1':  'Afek depresi (sedih dan mudah menangis)',
    'G2':  'Hilang minat dan kegembiraan',
    'G3':  'Mudah lelah dan menurunnya aktivitas',
    'G4':  'Konsentrasi menurun',
    'G5':  'Mudah marah dan emosi',
    'G6':  'Harga diri dan kepercayaan diri berkurang',
    'G7':  'Rasa bersalah dan tidak berguna',
    'G8':  'Merasa masa depan suram dan pesimistis',
    'G9':  'Kesulitan dalam pekerjaan dan kegiatan sosial',
    'G10': 'Kesulitan nyata untuk meneruskan kegiatan sosial',
    'G11': 'Gagasan/perbuatan membahayakan diri atau bunuh diri',
    'G12': 'Tidur terganggu',
    'G13': 'Perubahan nafsu makan',
}

MAX_RULE = 0.75

# ---------------------------------------------------------------------------
# CF Engine
# ---------------------------------------------------------------------------

def apply_rules(n_utama: int, n_lainnya: int) -> str:
    if n_utama <= 1:
        return 'Tidak Depresi'
    elif n_utama == 2:
        if n_lainnya <= 1:
            return 'Tidak Depresi'
        elif n_lainnya == 2:
            return 'Ringan'
        else:
            return 'Sedang'
    else:
        if n_lainnya == 0:
            return 'Tidak Depresi'
        elif n_lainnya < 4:
            return 'Sedang'
        else:
            return 'Berat'


def combine_cf(cf_values: list) -> float:
    if not cf_values:
        return 0.0
    result = cf_values[0]
    for cf in cf_values[1:]:
        if result >= 0 and cf >= 0:
            result = result + cf * (1 - result)
        elif result < 0 and cf < 0:
            result = result + cf * (1 + result)
        else:
            denom  = 1 - min(abs(result), abs(cf))
            result = (result + cf) / denom if denom != 0 else 0.0
    return round(result, 4)


def hybrid_predict(user_input: dict) -> dict:
    """
    Prediksi diagnosis menggunakan Hybrid CF + Gaussian Naive Bayes.

    Parameters
    ----------
    user_input : dict
        {kode_gejala: cf_user_value}
        Nilai cf_user_value antara 0.0 (Tidak) hingga 1.0 (Pasti).
        Gunakan CF_USER_MAP untuk konversi dari teks ke nilai numerik.

    Returns
    -------
    dict dengan kunci:
        n_utama, n_lainnya, cf_per_gejala, cf_final,
        rule_weight, nb_weight, rule_diagnosis,
        p_nb, hybrid_score, final_diagnosis, confidence
    """
    # Step 1: CF per gejala = CF_user x CF_pakar
    cf_per_gejala = {
        g: round(cf_u * CF_PAKAR[g], 4)
        for g, cf_u in user_input.items()
        if cf_u > 0
    }
    aktif = set(cf_per_gejala.keys())

    # Step 2: Jumlah gejala per kategori
    n_utama   = len(aktif & GEJALA_UTAMA)
    n_lainnya = len(aktif & GEJALA_LAINNYA)

    # Step 3: Rule diagnosis (PPDGJ-III)
    rule_diagnosis = apply_rules(n_utama, n_lainnya)

    # Step 4: CF kombinasi semua gejala aktif
    cf_final = combine_cf(list(cf_per_gejala.values()))

    # Step 5: GaussianNB — input berupa CF_gejala (kontinu)
    cf_input = pd.DataFrame(
        [[user_input.get(f'G{i}', 0.0) * CF_PAKAR[f'G{i}'] for i in range(1, 14)]],
        columns=FEATURE_COLS
    )
    p_nb = _get_model().predict_proba(cf_input)[0]

    # Step 6: Hybrid score — bobot terbatas (MAX_RULE = 0.75)
    rule_idx    = LABEL_MAP[rule_diagnosis]
    rule_vector = np.zeros(len(CLASS_LABELS))
    rule_vector[rule_idx] = 1.0

    if cf_final > 0:
        rule_weight  = cf_final * MAX_RULE
        nb_weight    = 1 - rule_weight
        hybrid_score = rule_weight * rule_vector + nb_weight * p_nb
    else:
        rule_weight  = 0.0
        nb_weight    = 1.0
        hybrid_score = p_nb.copy()

    final_idx       = int(hybrid_score.argmax())
    final_diagnosis = LABEL_NAMES[final_idx]

    return {
        'n_utama':         n_utama,
        'n_lainnya':       n_lainnya,
        'cf_per_gejala':   cf_per_gejala,
        'cf_final':        cf_final,
        'rule_weight':     round(rule_weight, 4),
        'nb_weight':       round(nb_weight, 4),
        'rule_diagnosis':  rule_diagnosis,
        'p_nb':            dict(zip(CLASS_LABELS, p_nb.round(4).tolist())),
        'hybrid_score':    dict(zip(CLASS_LABELS, hybrid_score.round(4).tolist())),
        'final_diagnosis': final_diagnosis,
        'confidence':      round(float(hybrid_score[final_idx]) * 100, 2),
    }
