import json
from pathlib import Path

def save_json(data, path: str):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"✅ Saved: {Path(path).resolve()}")
