from typing import List
import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from services.waveform_service import WaveformFaultAnalyzer

app = FastAPI(title="GridMind Waveform AI Service", version="1.1.0")

# السماح للـ Frontend (React / Vite) بالاتصال بالسيرفر من أي دومين
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# تحميل الموديل مرة واحدة عند تشغيل السيرفر لضمان سرعة الاستجابة
waveform_analyzer = WaveformFaultAnalyzer(bundle_path="models/gridmind_waveform_bundle.joblib")


# --- نماذج البيانات للوضع اللايف (Live Stream Schema) ---
class WaveformSample(BaseModel):
    voltage_phase_a: float
    voltage_phase_b: float
    voltage_phase_c: float
    current_phase_a: float
    current_phase_b: float
    current_phase_c: float


class LiveWaveformPayload(BaseModel):
    asset_id: str = "TL_1"
    samples: List[WaveformSample]


# --- 1. فحص حالة السيرفر والموديل ---
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": waveform_analyzer.bundle is not None,
        "model_version": waveform_analyzer.bundle["model_version"] if waveform_analyzer.bundle else None,
        "supported_modes": ["csv_batch_upload", "live_json_stream"],
    }


# --- 2. وضع رفع الملفات التاريخية (CSV Batch Mode) ---
@app.post("/api/v1/ai/waveform-analyze")
async def analyze_waveform_file(
    file: UploadFile = File(...),
    asset_id: str = Form("TL_1"),
):
    content = await file.read()
    result = waveform_analyzer.analyze_csv_bytes(content, asset_id=asset_id)
    return result


# --- 3. وضع البث المباشر (Live Real-time Stream Mode) ---
@app.post("/api/v1/ai/waveform-stream")
def analyze_live_stream(payload: LiveWaveformPayload):
    # تحويل القراءات القادمة لايف في الذاكرة مباشرة بدون إنشاء أي ملفات
    df = pd.DataFrame([s.model_dump() for s in payload.samples])
    result = waveform_analyzer.analyze_dataframe(df, asset_id=payload.asset_id)
    return result
