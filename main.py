from typing import List
import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from services.waveform_service import WaveformFaultAnalyzer

app = FastAPI(title="GridMind Waveform AI Service", version="1.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

waveform_analyzer = WaveformFaultAnalyzer(bundle_path="models/gridmind_waveform_bundle.joblib")


# --- Schemas for Mode 2: Live Waveform Stream ---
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


# --- Schema for Mode 3: Single Pre-computed RMS Reading (7 values) ---
class SingleRMSPayload(BaseModel):
    asset_id: str = "TL_1"
    va_rms: float
    vb_rms: float
    vc_rms: float
    ia_rms: float
    ib_rms: float
    ic_rms: float
    i0_rms: float = 0.0


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": waveform_analyzer.bundle is not None,
        "model_version": waveform_analyzer.bundle["model_version"] if waveform_analyzer.bundle else None,
        "supported_modes": [
            "1_csv_batch_upload",
            "2_live_waveform_stream",
            "3_single_rms_reading"
        ],
    }


# --- MODE 1: Historical CSV Batch Upload ---
@app.post("/api/v1/ai/waveform-analyze")
async def analyze_waveform_file(
    file: UploadFile = File(...),
    asset_id: str = Form("TL_1"),
):
    content = await file.read()
    result = waveform_analyzer.analyze_csv_bytes(content, asset_id=asset_id)
    return result


# --- MODE 2: Live Real-Time Waveform Stream ---
@app.post("/api/v1/ai/waveform-stream")
def analyze_live_stream(payload: LiveWaveformPayload):
    df = pd.DataFrame([s.model_dump() for s in payload.samples])
    result = waveform_analyzer.analyze_dataframe(df, asset_id=payload.asset_id)
    return result


# --- MODE 3: Single Pre-Computed RMS Reading (7 Values) ---
@app.post("/api/v1/ai/predict-single")
def predict_single_rms(payload: SingleRMSPayload):
    return waveform_analyzer.predict_single_rms(
        va_rms=payload.va_rms,
        vb_rms=payload.vb_rms,
        vc_rms=payload.vc_rms,
        ia_rms=payload.ia_rms,
        ib_rms=payload.ib_rms,
        ic_rms=payload.ic_rms,
        i0_rms=payload.i0_rms,
        asset_id=payload.asset_id,
    )
