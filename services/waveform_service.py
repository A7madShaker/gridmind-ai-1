import io
import os
import joblib
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "voltage_phase_a", "voltage_phase_b", "voltage_phase_c",
    "current_phase_a", "current_phase_b", "current_phase_c",
]


def build_feature_dict_from_rms(
    va_rms: float, vb_rms: float, vc_rms: float,
    ia_rms: float, ib_rms: float, ic_rms: float,
    i0_rms: float
) -> dict:
    """Builds the exact 16-feature dictionary expected by the trained models from RMS values."""
    v_mean = (va_rms + vb_rms + vc_rms) / 3.0 + 1e-6
    i_mean = (ia_rms + ib_rms + ic_rms) / 3.0 + 1e-6

    return {
        "va_rms": float(va_rms), "vb_rms": float(vb_rms), "vc_rms": float(vc_rms),
        "ia_rms": float(ia_rms), "ib_rms": float(ib_rms), "ic_rms": float(ic_rms),
        "i0_rms": float(i0_rms),
        "va_ratio": float(va_rms / v_mean),
        "vb_ratio": float(vb_rms / v_mean),
        "vc_ratio": float(vc_rms / v_mean),
        "ia_ratio": float(ia_rms / i_mean),
        "ib_ratio": float(ib_rms / i_mean),
        "ic_ratio": float(ic_rms / i_mean),
        "i0_ratio": float(i0_rms / i_mean),
        "v_imbalance": float((max(va_rms, vb_rms, vc_rms) - min(va_rms, vb_rms, vc_rms)) / v_mean),
        "i_imbalance": float((max(ia_rms, ib_rms, ic_rms) - min(ia_rms, ib_rms, ic_rms)) / i_mean),
    }


def compute_window_features(window_array: np.ndarray) -> dict:
    """Extracts RMS, Zero-Sequence Current (I0), and scale-invariant ratios from a 1-cycle window."""
    va, vb, vc = window_array[:, 0], window_array[:, 1], window_array[:, 2]
    ia, ib, ic = window_array[:, 3], window_array[:, 4], window_array[:, 5]

    va_rms = float(np.sqrt(np.mean(va ** 2)))
    vb_rms = float(np.sqrt(np.mean(vb ** 2)))
    vc_rms = float(np.sqrt(np.mean(vc ** 2)))
    ia_rms = float(np.sqrt(np.mean(ia ** 2)))
    ib_rms = float(np.sqrt(np.mean(ib ** 2)))
    ic_rms = float(np.sqrt(np.mean(ic ** 2)))
    i0_rms = float(np.sqrt(np.mean((ia + ib + ic) ** 2)))

    return build_feature_dict_from_rms(va_rms, vb_rms, vc_rms, ia_rms, ib_rms, ic_rms, i0_rms)


class WaveformFaultAnalyzer:
    def __init__(self, bundle_path: str = "models/gridmind_waveform_bundle.joblib"):
        self.bundle_path = bundle_path
        self.bundle = None
        if os.path.exists(bundle_path):
            self.bundle = joblib.load(bundle_path)

    def _infer_single_feature_row(self, feats: dict) -> dict:
        det_model = self.bundle["detection_model"]
        cls_model = self.bundle["classification_model"]
        feature_cols = self.bundle["feature_cols"]
        fault_labels = self.bundle["fault_labels"]

        X = pd.DataFrame([feats])[feature_cols]
        det_pred = int(det_model.predict(X)[0])
        det_prob = float(np.max(det_model.predict_proba(X)[0]))

        if det_pred == 1:
            return {
                "is_fault": False,
                "fault_type_id": 1,
                "fault_code": "NORMAL",
                "fault_name": "Healthy Operation",
                "severity": "none",
                "confidence": round(det_prob, 4),
                "physics_verified": True,
                "i0_rms": round(feats["i0_rms"], 2),
                "max_current_rms": round(max(feats["ia_rms"], feats["ib_rms"], feats["ic_rms"]), 2),
                "priority_score": 0.0,
            }

        cls_pred = int(cls_model.predict(X)[0])
        cls_prob = float(np.max(cls_model.predict_proba(X)[0]))
        meta = fault_labels[cls_pred]

        has_ground_current = feats["i0_rms"] > 25.0
        physics_verified = bool(meta["ground_involved"] == has_ground_current)
        max_i = max(feats["ia_rms"], feats["ib_rms"], feats["ic_rms"])
        priority_score = round((max_i / 132.0) * 50 + (feats["i0_rms"] / 132.0) * 30, 1)

        return {
            "is_fault": True,
            "fault_type_id": cls_pred,
            "fault_code": meta["code"],
            "fault_name": meta["name"],
            "severity": meta["severity"],
            "confidence": round(cls_prob, 4),
            "physics_verified": physics_verified,
            "i0_rms": round(feats["i0_rms"], 2),
            "max_current_rms": round(max_i, 2),
            "priority_score": priority_score,
        }

    def predict_single_rms(
        self,
        va_rms: float, vb_rms: float, vc_rms: float,
        ia_rms: float, ib_rms: float, ic_rms: float,
        i0_rms: float = 0.0,
        asset_id: str = "TL_1",
    ) -> dict:
        if self.bundle is None:
            return {"status": "unavailable", "execution_mode": "real", "error": "Model bundle not loaded."}

        feats = build_feature_dict_from_rms(va_rms, vb_rms, vc_rms, ia_rms, ib_rms, ic_rms, i0_rms)
        prediction = self._infer_single_feature_row(feats)

        return {
            "status": "success",
            "execution_mode": "real",
            "input_mode": "single_rms_reading",
            "model_version": self.bundle["model_version"],
            "asset_id": asset_id,
            "diagnosis_summary": "fault_detected" if prediction["is_fault"] else "healthy",
            "result": prediction,
        }

    def analyze_csv_bytes(self, file_bytes: bytes, asset_id: str = "TL_1") -> dict:
        if self.bundle is None:
            return {
                "status": "unavailable",
                "execution_mode": "real",
                "error": f"Model artifact not found at {self.bundle_path}.",
            }
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except Exception as exc:
            return {"status": "invalid_input", "execution_mode": "real", "error": f"Invalid CSV format: {exc}"}

        return self.analyze_dataframe(df, asset_id=asset_id)

    def analyze_dataframe(self, df: pd.DataFrame, asset_id: str = "TL_1") -> dict:
        if self.bundle is None:
            return {"status": "unavailable", "execution_mode": "real", "error": "Model bundle not loaded."}

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            return {
                "status": "invalid_input",
                "execution_mode": "real",
                "error": f"Missing required columns: {missing}. Expected waveform columns, not SCADA RMS logs.",
            }

        window_size = self.bundle["window_size"]
        step_size = self.bundle["step_size"]
        if len(df) < window_size:
            return {
                "status": "invalid_input",
                "execution_mode": "real",
                "error": f"Minimum {window_size} samples (1 cycle at 50Hz) required, got {len(df)}.",
            }

        vals = df[REQUIRED_COLUMNS].values
        window_results = []

        for start in range(0, len(vals) - window_size + 1, step_size):
            end = start + window_size
            feats = compute_window_features(vals[start:end])
            res = self._infer_single_feature_row(feats)
            res["sample_start"] = start
            res["sample_end"] = end
            window_results.append(res)

        incidents = self._consolidate_incidents(window_results)
        overall_status = "fault_detected" if incidents else "healthy"

        return {
            "status": "success",
            "execution_mode": "real",
            "model_version": self.bundle["model_version"],
            "asset_id": asset_id,
            "diagnosis_summary": overall_status,
            "total_samples": len(df),
            "total_windows_analyzed": len(window_results),
            "fault_windows_count": sum(1 for w in window_results if w["is_fault"]),
            "detected_incidents_count": len(incidents),
            "incidents": incidents,
        }

    def _consolidate_incidents(self, windows: list) -> list:
        incidents = []
        current = None
        for w in windows:
            if not w["is_fault"]:
                if current:
                    incidents.append(current)
                    current = None
                continue
            if current and current["fault_code"] == w["fault_code"]:
                current["sample_end"] = w["sample_end"]
                current["window_count"] += 1
                current["duration_ms"] = round((current["sample_end"] - current["sample_start"]) * 0.12, 2)
                current["peak_current_rms"] = max(current["peak_current_rms"], w["max_current_rms"])
                current["peak_i0_rms"] = max(current["peak_i0_rms"], w["i0_rms"])
                current["priority_score"] = max(current["priority_score"], w["priority_score"])
            else:
                if current:
                    incidents.append(current)
                current = {
                    "incident_id": f"INC-{len(incidents) + 1:03d}",
                    "fault_code": w["fault_code"],
                    "fault_name": w["fault_name"],
                    "severity": w["severity"],
                    "sample_start": w["sample_start"],
                    "sample_end": w["sample_end"],
                    "window_count": 1,
                    "duration_ms": round((w["sample_end"] - w["sample_start"]) * 0.12, 2),
                    "confidence": w["confidence"],
                    "physics_verified": w["physics_verified"],
                    "peak_current_rms": w["max_current_rms"],
                    "peak_i0_rms": w["i0_rms"],
                    "priority_score": w["priority_score"],
                }
        if current:
            incidents.append(current)
        incidents.sort(key=lambda x: x["priority_score"], reverse=True)
        return incidents
