from typing import List, Dict

def merge_events(raw_events: List[Dict], step: int = 8) -> List[Dict]:
    """
    raw_events: [{"label": str, "start_idx": int, "end_idx": int, "conf": float}]
    Unisce eventi contigui con stessa etichetta e separazione <= step.
    """
    if not raw_events:
        return []
    events = []
    last = None
    for ev in raw_events:
        if last and last["label"] == ev["label"] and ev["start_idx"] <= last["end_idx"] + step:
            last["end_idx"] = ev["end_idx"]
            last["conf"] = max(last["conf"], ev["conf"])
        else:
            if last: events.append(last)
            last = ev
    if last: events.append(last)
    return events

def label_to_result(label: str):
    if label.startswith("corretto_"):
        return {"ok": True, "reason": None, "bin_used": label.split("_", 1)[1]}
    if label == "errore_rifiuto_a_terra":
        return {"ok": False, "reason": "rifiuto_a_terra", "bin_used": None}
    if label == "errore_cassonetto_sbagliato":
        return {"ok": False, "reason": "cassonetto_sbagliato", "bin_used": None}
    if label == "errore_autenticazione":
        return {"ok": False, "reason": "autenticazione_fallita", "bin_used": None}
    if label == "nessun_conferimento":
        return {"ok": False, "reason": "nessun_conferimento_dopo_autenticazione", "bin_used": None}
    return {"ok": False, "reason": "indeterminato", "bin_used": None}

def summarize(events: List[dict]):
    ok = sum(1 for e in events if e.get("ok"))
    err = sum(1 for e in events if not e.get("ok"))
    return {"ok": ok, "error": err}
