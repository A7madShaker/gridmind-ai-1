from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from services.waveform_service import WaveformFaultAnalyzer

app = FastAPI(title="GridMind Waveform AI Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

waveform_analyzer = WaveformFaultAnalyzer(bundle_path="models/gridmind_waveform_bundle.joblib")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": waveform_analyzer.bundle is not None,
        "model_version": waveform_analyzer.bundle["model_version"] if waveform_analyzer.bundle else None,
    }


@app.post("/api/v1/ai/waveform-analyze")
async def analyze_waveform_file(
    file: UploadFile = File(...),
    asset_id: str = Form("TL_1"),
):
    content = await file.read()
    result = waveform_analyzer.analyze_csv_bytes(content, asset_id=asset_id)
    return result
