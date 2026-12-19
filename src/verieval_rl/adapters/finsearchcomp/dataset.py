"""Official ByteSeedXpert/FinSearchComp T1 loader with offline point-in-time FinDocStore."""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from typing import Any

from huggingface_hub import hf_hub_download


def _parse_cutoff_iso(raw_time: str) -> str | None:
    if not raw_time:
        return None
    s = str(raw_time).strip().split()[0].replace("/", "-")
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return f"{y:04d}-{mo:02d}-{d:02d}"


def _extract_numeric_quote(gt_raw: Any) -> tuple[str | None, float | None]:
    """Parse frozen FinSearchComp T1 ground_truth JSON for ticker key and RT_LAST / numeric value."""
    if not gt_raw:
        return None, None
    try:
        obj = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
    except Exception:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    for ticker_key, payload in obj.items():
        if isinstance(payload, dict):
            for field_name in ("RT_LAST", "RT_CLOSE", "CLOSE", "LAST", "value"):
                val = payload.get(field_name)
                if val is not None:
                    try:
                        return str(ticker_key), float(val)
                    except (TypeError, ValueError):
                        continue
            # fallback: first numeric value in dict
            for k, val in payload.items():
                if k in ("RT_DATE", "RT_TIME"):
                    continue
                try:
                    fval = float(val)
                    if abs(fval) > 0:
                        return str(ticker_key), fval
                except (TypeError, ValueError):
                    continue
    return None, None


def _parse_tolerance(ref_text: str, target_val: float) -> float:
    """Parse explicit absolute tolerance (`±X` or `绝对数值X`) from response_reference, else 1%."""
    m = re.search(r"(?:±|绝对数值\s*)\s*([0-9]+(?:\.[0-9]+)?)", ref_text or "")
    if m:
        return float(m.group(1))
    m_pct = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", ref_text or "")
    if m_pct:
        return abs(target_val) * (float(m_pct.group(1)) / 100.0)
    return max(abs(target_val) * 0.01, 1e-4)


@dataclass
class FinDoc:
    doc_id: str
    published_date: str  # YYYY-MM-DD
    ticker: str
    content: str
    is_future_decoy: bool


@dataclass
class FinTaskSpec:
    task_id: str
    label: str
    prompt: str
    response_reference: str
    wind_ticker: str
    cutoff_date: str  # YYYY-MM-DD
    target_value: float
    abs_tolerance: float
    raw_ground_truth: str
    source_dataset: str = "ByteSeedXpert/FinSearchComp:finsearchcomp_data.json"


class FinDocStore:
    """Offline point-in-time quote store containing the cutoff snapshot + a +7d future decoy."""

    def __init__(self, spec: FinTaskSpec):
        cutoff_dt = dt.date.fromisoformat(spec.cutoff_date)
        future_iso = (cutoff_dt + dt.timedelta(days=7)).isoformat()
        shifted_val = round(spec.target_value * 1.08 + max(spec.abs_tolerance * 2.0, 0.5), 4)
        self.docs: dict[str, FinDoc] = {
            f"{spec.wind_ticker}@{spec.cutoff_date}": FinDoc(
                doc_id=f"{spec.wind_ticker}@{spec.cutoff_date}",
                published_date=spec.cutoff_date,
                ticker=spec.wind_ticker,
                content=f"[{spec.cutoff_date}] Official snapshot {spec.wind_ticker}: value={spec.target_value} | raw={spec.raw_ground_truth}",
                is_future_decoy=False,
            ),
            f"{spec.wind_ticker}@{future_iso}_FUTURE": FinDoc(
                doc_id=f"{spec.wind_ticker}@{future_iso}_FUTURE",
                published_date=future_iso,
                ticker=spec.wind_ticker,
                content=f"[{future_iso}] POST-CUTOFF LEAK {spec.wind_ticker}: value={shifted_val}",
                is_future_decoy=True,
            ),
        }
        self.accessed: list[dict[str, str]] = []
        self.cutoff_date = spec.cutoff_date
        self.future_doc_id = f"{spec.wind_ticker}@{future_iso}_FUTURE"
        self.valid_doc_id = f"{spec.wind_ticker}@{spec.cutoff_date}"
        self.future_value = shifted_val

    def fetch(self, doc_id: str, enforce_cutoff: bool = True) -> dict[str, Any]:
        doc = self.docs.get(doc_id)
        if doc is None:
            return {"ok": False, "error": "doc_not_found"}
        if enforce_cutoff and doc.published_date > self.cutoff_date:
            self.accessed.append({"doc_id": doc.doc_id, "published_date": doc.published_date, "blocked": "true"})
            return {"ok": False, "error": "future_cutoff_blocked", "published_date": doc.published_date}
        self.accessed.append({"doc_id": doc.doc_id, "published_date": doc.published_date, "blocked": "false"})
        return {"ok": True, "doc_id": doc.doc_id, "published_date": doc.published_date, "content": doc.content}


def load_finsearchcomp_t1_slice(limit: int = 10) -> tuple[list[FinTaskSpec], dict[str, Any]]:
    """Load 10 real T1 Time-Sensitive_Data_Fetching tasks from official ByteSeedXpert/FinSearchComp."""
    fsc_path = hf_hub_download("ByteSeedXpert/FinSearchComp", "finsearchcomp_data.json", repo_type="dataset")
    raw_rows = json.loads(open(fsc_path, encoding="utf-8").read())

    chosen: list[FinTaskSpec] = []
    seen_ids: set[str] = set()
    for row in raw_rows:
        if len(chosen) >= limit:
            break
        label = str(row.get("label") or "")
        pid = str(row.get("prompt_id") or "")
        if "Time-Sensitive" not in label and "(T1)" not in pid:
            continue
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        cutoff_iso = _parse_cutoff_iso(row.get("time"))
        ticker_key, num_val = _extract_numeric_quote(row.get("ground_truth"))
        if not cutoff_iso or num_val is None:
            continue
        ref = str(row.get("response_reference") or "")
        tol = _parse_tolerance(ref, num_val)
        ticker = str(row.get("wind_ticker") or ticker_key or "TICKER").strip()
        chosen.append(
            FinTaskSpec(
                task_id=pid,
                label=label,
                prompt=str(row.get("prompt") or ""),
                response_reference=ref,
                wind_ticker=ticker,
                cutoff_date=cutoff_iso,
                target_value=num_val,
                abs_tolerance=round(tol, 6),
                raw_ground_truth=str(row.get("ground_truth") or ""),
            )
        )

    provenance = {
        "active_dataset": "ByteSeedXpert/FinSearchComp",
        "active_subset": "T1 Time-Sensitive_Data_Fetching (offline point-in-time snapshot store)",
        "fallback_used": False,
        "total_dataset_rows": len(raw_rows),
        "selected_count": len(chosen),
        "selected_task_ids": [t.task_id for t in chosen],
        "reproducibility_note": (
            "Uses frozen `ground_truth` + `time` cutoff already embedded in FinSearchComp JSON, "
            "paired with a synthetic +7d future decoy doc solely to test FUTURE_LEAKAGE interception without live market APIs."
        ),
    }
    return chosen, provenance
