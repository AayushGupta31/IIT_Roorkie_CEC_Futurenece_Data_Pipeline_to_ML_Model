from pathlib import Path

import pandas as pd

from triage import LABEL_COLUMN, TEXT_COLUMN, evaluate, load_model, print_json


def main() -> None:
    eval_path = Path("data/eval40.csv")
    llm_path = Path("outputs/llm_eval40_answers.csv")
    if not eval_path.is_file() or not llm_path.is_file():
        raise SystemExit("Run make_eval40.py and run_llm.py before comparing both routers.")

    eval_frame = pd.read_csv(eval_path)
    model = load_model()
    classical_predictions = model.predict(eval_frame[TEXT_COLUMN].astype(str))
    classical_metrics = evaluate(eval_frame[LABEL_COLUMN], classical_predictions)

    llm_outputs = pd.read_csv(llm_path)
    llm_predictions = llm_outputs["mapped_desk"].fillna("__UNPARSEABLE__")
    llm_metrics = evaluate(llm_outputs["true_desk"], llm_predictions)

    table = pd.DataFrame(
        [
            {"router": "TF-IDF + logistic regression", **classical_metrics},
            {"router": "LLM", **llm_metrics},
        ]
    )
    print(table.to_markdown(index=False, floatfmt=".3f"))
    Path("outputs").mkdir(exist_ok=True)
    table.to_csv("outputs/eval40_comparison.csv", index=False)
    print("\nUnparseable LLM answers:", int(llm_outputs["mapped_desk"].isna().sum()))
    print_json({"saved": "outputs/eval40_comparison.csv"})


if __name__ == "__main__":
    main()
