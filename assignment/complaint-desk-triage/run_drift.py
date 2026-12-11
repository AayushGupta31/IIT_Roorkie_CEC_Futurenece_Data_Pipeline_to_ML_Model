"""Evaluate the trained classical router on the later drift window."""

import json
from pathlib import Path

from triage import LABEL_COLUMN, TEXT_COLUMN, audit, evaluate, load_complaints, load_model, print_json


def main() -> None:
    data_path = Path("data/drift_window.csv")
    frame = load_complaints(data_path)
    model = load_model()
    predictions = model.predict(frame[TEXT_COLUMN])
    results = {
        "rows": len(frame),
        "audit": audit(frame),
        "metrics": evaluate(frame[LABEL_COLUMN], predictions),
    }

    output_path = Path("outputs/drift_window_metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_json(results)
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
