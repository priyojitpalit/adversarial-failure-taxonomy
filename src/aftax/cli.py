from __future__ import annotations

import argparse

from aftax.config.schema import load_experiment_config
from aftax.core.pipeline import ExperimentPipeline
from aftax.core.taxonomy_runner import TaxonomyRunner



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aftax")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True)

    taxonomy_parser = subparsers.add_parser("taxonomy")
    taxonomy_parser.add_argument("--config", required=True)
    taxonomy_parser.add_argument("--run-id", default="latest")

    full_parser = subparsers.add_parser("full")
    full_parser.add_argument("--config", required=True)

    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_experiment_config(args.config)

    if args.command == "run":
        ExperimentPipeline(config).run()
    elif args.command == "taxonomy":
        TaxonomyRunner(config).run(run_id=args.run_id)
    elif args.command == "full":
        artifacts = ExperimentPipeline(config).run()
        TaxonomyRunner(config).run(run_id=artifacts.run_id)
    else:
        parser.error("Unknown command")


if __name__ == "__main__":
    main()
