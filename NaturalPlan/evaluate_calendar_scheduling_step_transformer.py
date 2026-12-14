"""NaturalPlan step transformer Best-of-N using the original evaluator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.transformer_bon.step_transformer import load_step_transformer_entry

_entry = load_step_transformer_entry(Path(__file__).with_name("bon_runner_calendar.py"),
                                     "NaturalPlan._step_transformer_calendar")
run_bon = _entry.run_bon

def main(argv=None):
    return run_bon("calendar", "data/calendar_scheduling.json", argv)

if __name__ == "__main__":
    main()
