"""Judge both example kernels from Python:  python judge_it.py"""
from pathlib import Path

from kernel_judge import Candidate, Judge

HERE = Path(__file__).parent

if __name__ == "__main__":                     # needed: the judge starts other processes
    with Judge(HERE / "kernel_judge.toml") as judge:
        for file in sorted((HERE / "kernels").glob("*.json")):
            verdict = judge.run(Candidate.load(file))
            print(f"--- {file.name}: {'accepted' if verdict.accepted else 'rejected'}\n{verdict.summary}\n")
