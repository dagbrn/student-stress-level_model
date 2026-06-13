from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from predictor import hybrid_predict, CF_USER_MAP, CF_PAKAR, GEJALA_NAMA

app = FastAPI(
    title='Sistem Pakar Deteksi Tingkat Stres Mahasiswa',
    description='Hybrid Certainty Factor + Gaussian Naive Bayes',
    version='1.0.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],  # ganti dengan domain Next.js saat production
    allow_methods=['POST', 'GET'],
    allow_headers=['*'],
)

# ---------------------------------------------------------------------------
# Schema request
# ---------------------------------------------------------------------------

VALID_LEVELS = list(CF_USER_MAP.keys())
VALID_GEJALA = list(CF_PAKAR.keys())


class PredictRequest(BaseModel):
    """
    Input prediksi: dict berisi gejala yang dirasakan beserta tingkat keyakinan.

    Contoh:
    {
        "gejala": {
            "G1": "Hampir Pasti",
            "G2": "Pasti",
            "G5": "Mungkin"
        }
    }

    Gejala yang tidak disertakan dianggap tidak dirasakan (CF_user = 0).
    Tingkat keyakinan yang valid: Tidak, Mungkin, Kemungkinan Besar, Hampir Pasti, Pasti.
    """
    gejala: dict[str, str] = Field(
        ...,
        example={'G1': 'Hampir Pasti', 'G2': 'Pasti', 'G5': 'Mungkin'},
    )

    @field_validator('gejala')
    @classmethod
    def validate_gejala(cls, v):
        for kode, level in v.items():
            if kode not in VALID_GEJALA:
                raise ValueError(f"Kode gejala tidak valid: '{kode}'. Valid: {VALID_GEJALA}")
            if level not in VALID_LEVELS:
                raise ValueError(f"Level keyakinan tidak valid: '{level}'. Valid: {VALID_LEVELS}")
        return v


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get('/')
def root():
    return {
        'status': 'ok',
        'info': 'Sistem Pakar Deteksi Tingkat Stres Mahasiswa',
        'docs': '/docs',
    }


@app.get('/gejala')
def list_gejala():
    """Daftar semua gejala beserta kode, nama, dan CF pakar."""
    return {
        kode: {
            'nama':     GEJALA_NAMA[kode],
            'cf_pakar': CF_PAKAR[kode],
        }
        for kode in CF_PAKAR
    }


@app.post('/predict')
def predict(request: PredictRequest):
    """
    Prediksi diagnosis tingkat stres/depresi mahasiswa.

    Mengembalikan:
    - final_diagnosis : hasil akhir diagnosis
    - confidence      : tingkat keyakinan sistem (%)
    - rule_diagnosis  : diagnosis dari aturan PPDGJ-III
    - cf_final        : nilai CF kombinasi seluruh gejala aktif
    - rule_weight     : bobot rule pakar dalam keputusan akhir
    - nb_weight       : bobot Naive Bayes dalam keputusan akhir
    - p_nb            : probabilitas per kelas dari Gaussian Naive Bayes
    - hybrid_score    : skor hybrid per kelas (hasil integrasi CF + NB)
    - cf_per_gejala   : CF per gejala setelah dikalikan CF pakar
    - n_utama         : jumlah gejala utama yang aktif
    - n_lainnya       : jumlah gejala lainnya yang aktif
    """
    try:
        # konversi level teks → nilai numerik CF_user
        user_input = {
            kode: CF_USER_MAP[level]
            for kode, level in request.gejala.items()
        }
        hasil = hybrid_predict(user_input)
        return {'status': 'ok', 'hasil': hasil}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
