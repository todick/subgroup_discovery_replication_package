"""Submit one experiment as a SLURM job array: one line of the job file per array task.

Run from anywhere; paths default to this repository. Examples:

    python scripts/job_submitter.py rq1/number_of_subgroups workload -m beam-mean
    python scripts/job_submitter.py rq4/feature_selection distance_based -m sd_guided_empty -c VP9,7z
    python scripts/job_submitter.py rq2/scalability_features workload -m dfs-mean -c h2 -t 0-04:00:00 --dry-run

Results are written per seed (e.g. results/RQ1/<method>/<experiment>/<dataset>/<system>/<seed>.csv).
Merge them afterwards with `python scripts/concat_csvs.py results/<RQ> --cleanup`.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from src.loaders.datasets import get_casestudy_names  # noqa: E402

EXECUTE_SCRIPT = REPO_DIR / "scripts" / "execute_job.sh"

SD_METHODS = ["dfs-mean", "beam-kl", "beam-mean", "rsd", "syflow", "cart"]
RQ4_METHODS = ["linear", "sd_guided", "sd_guided_empty", "stepwise", "stepwise_empty", "cart"]
EXPERIMENTS = [
    "rq1/number_of_subgroups", "rq1/number_of_predicates", "rq1/distributions",
    "rq2/sampling", "rq2/scalability_features", "rq2/scalability_samples",
    "rq3/real_world", "rq4/feature_selection", "hyperparameters",
]
# Experiments that run once per system rather than once per seed
SINGLE_RUN = {"rq3/real_world"}


def default_memory(experiment, method):
    """Memory in MB. SyFlow and RSD need the most; RQ4 one-hot encodes large systems such as VP9."""
    if method in ("syflow", "rsd"):
        return 64000
    if experiment == "rq4/feature_selection":
        return 32000
    return 16000


def build_jobs(args, job_prefix):
    script = f"experiments/{args.experiment}.py"
    repetitions = 1 if args.experiment in SINGLE_RUN else args.repetitions
    selected = None if args.casestudies is None else args.casestudies.split(",")
    jobs = []
    for casestudy in get_casestudy_names(args.dataset):
        if selected is not None and casestudy not in selected:
            continue
        base = f"{job_prefix} {script} {args.dataset} {casestudy} --method {args.method}"
        if args.experiment == "rq4/feature_selection":
            # RQ4 can run a range of seeds per process, loading the data only once
            for first in range(0, repetitions, args.seeds_per_job):
                last = min(first + args.seeds_per_job, repetitions) - 1
                jobs.append(f"{base} --seed {first} --last_seed {last}")
            continue
        for seed in range(repetitions):
            if args.experiment == "rq1/distributions":
                jobs += [f"{base} --seed {seed} --target_idx {i}" for i in range(5)]
            elif args.experiment == "rq2/sampling":
                jobs += [f"{base} --seed {seed} --sampling_idx {i}" for i in range(8)]
            else:
                jobs.append(f"{base} --seed {seed}")
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("dataset", choices=["distance_based", "workload"])
    parser.add_argument("-m", "--method", default="syflow", choices=sorted(set(SD_METHODS + RQ4_METHODS)))
    parser.add_argument("-r", "--repetitions", type=int, default=100, help="Seeds 0 to r-1")
    parser.add_argument("-t", "--time", default="0-01:00:00", help="Time limit per array task")
    parser.add_argument("-c", "--casestudies", default=None, help="Comma-separated systems; default: all of the dataset")
    parser.add_argument("--mem", type=int, default=None, help="Memory per task in MB; default depends on method")
    parser.add_argument("--seeds-per-job", dest="seeds_per_job", type=int, default=10,
                        help="RQ4 only: seeds per array task")
    parser.add_argument("--constraint", default=os.environ.get("SLURM_CONSTRAINT", "kine"),
                        help="sbatch --constraint; empty string to omit")
    parser.add_argument("--venv", default=os.environ.get("VENV_DIR", str(REPO_DIR / "venv")),
                        help="Virtual environment to activate in each task")
    parser.add_argument("--dry-run", action="store_true", help="Write the job file and print the sbatch command only")
    args = parser.parse_args()

    if args.experiment == "rq4/feature_selection" and args.method not in RQ4_METHODS:
        parser.error(f"rq4/feature_selection supports {RQ4_METHODS}")
    if args.experiment != "rq4/feature_selection" and args.method not in SD_METHODS:
        parser.error(f"--method {args.method} is only available for rq4/feature_selection")

    job_id = int(time.time() * 1000)
    log_dir = REPO_DIR / "logs" / str(job_id)
    job_file = REPO_DIR / "jobs" / f"{args.experiment.replace('/', '_')}_{args.method}_{args.dataset}_{job_id}.txt"
    job_prefix = f"cd {shlex.quote(str(REPO_DIR))} && source {shlex.quote(args.venv)}/bin/activate && python"

    jobs = build_jobs(args, job_prefix)
    if not jobs:
        sys.exit("No jobs: check --casestudies against the dataset's systems")
    log_dir.mkdir(parents=True, exist_ok=True)
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text("\n".join(jobs) + "\n")

    mem = args.mem or default_memory(args.experiment, args.method)
    sbatch = [
        "sbatch",
        f"--job-name={args.method}_{args.experiment.replace('/', '_')}",
        f"--array=1-{len(jobs)}",
        f"--time={args.time}",
        f"--mem={mem}",
        "--ntasks-per-core=1",
        f"--output={log_dir}/%A_%a.log",
    ]
    if args.constraint:
        sbatch.append(f"--constraint={args.constraint}")
    sbatch += [str(EXECUTE_SCRIPT), str(job_file)]

    print(f"{len(jobs)} tasks for {args.experiment} with {args.method} on {args.dataset} ({mem} MB, {args.time})")
    print(f"Job file: {job_file}")
    print(" ".join(shlex.quote(part) for part in sbatch))
    if not args.dry_run:
        subprocess.run(sbatch, check=True)
