from pathlib import Path

from triage import audit, load_complaints, print_json, train_and_log


def main() -> None:
    data_path = Path("data/halden_sample.csv")
    frame = load_complaints(data_path)
    print("C1 audit:")
    print_json(audit(frame))

    result = train_and_log(frame)
    print("\nC2 held-out results:")
    print_json(
        {
            "metrics": result["metrics"],
            "mlflow_run_id": result["run_id"],
            "model_path": result["model_path"],
            "confusion_matrix_labels": [
                "Credit reporting",
                "Debt collection",
                "Cards",
                "Bank and transfers",
                "Mortgage",
                "Student loan",
                "Vehicle loan",
                "Other lending",
            ],
            "confusion_matrix": result["confusion_matrix"].tolist(),
        }
    )


if __name__ == "__main__":
    main()
