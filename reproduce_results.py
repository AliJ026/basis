"""Run all offline verification checks, metric summaries, and figure generation for BASIS."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = [
    "basis/test_notebook_offline.py",
    "basis/export_latex_tables.py",
    "basis/generate_all_figures.py",
    "basis/make_fig1_concept.py",
]


def main() -> None:
    for rel in STEPS:
        print(f"\n=== Running {rel} ===")
        subprocess.run([sys.executable, str(ROOT / rel)], cwd=ROOT, check=True)
    print("\nAll offline checks, report summaries, and figures completed.")


if __name__ == "__main__":
    main()
