#!/usr/bin/env python3
import argparse
import sys

from deepnps import load_model_from_directory
from deepnps.utils.cli_utils import (
    get_model_loading_parser,
    setup_logging,
    supress_tensorflow_warnings,
)
from deepnps.utils.sampling_utils import collect_unique_samples


def print_samples(
    model_dir: str,
    num_samples: int,
    unique: bool = False,
    unique_batch_size: int = None,
    max_sampling_attempts: int = None,
    **model_kwargs,
) -> None:
    with load_model_from_directory(model_dir, **model_kwargs) as model:
        if unique:
            samples, stats = collect_unique_samples(
                sample_fn=model.sample,
                num_unique=num_samples,
                batch_size=unique_batch_size,
                max_attempts=max_sampling_attempts,
            )
            print(
                "Unique sampling: {unique_collected} unique valid molecules from "
                "{raw_generated} processed samples ({duplicate_generated} duplicates, "
                "{invalid_generated} invalid; {rounds} rounds).".format(**stats),
                file=sys.stderr,
            )
        else:
            samples = model.sample(num_samples)

    print("\n".join(samples))


def get_argparser() -> argparse.ArgumentParser:
    parser = get_model_loading_parser(description="Sample SMILES strings from a trained model.")
    parser.add_argument("NUM_SAMPLES", type=int, help="Number of samples to generate.")
    parser.add_argument(
        "--beam-size", dest="beam_size", type=int, help="Beam size to use during decoding."
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        help=(
            "Return NUM_SAMPLES unique valid molecules. Molecular identity is defined by "
            "RDKit canonical isomeric SMILES; duplicate and invalid samples are replaced by "
            "additional sampling."
        ),
    )
    parser.add_argument(
        "--unique-batch-size",
        type=int,
        default=None,
        help="Raw samples generated per uniqueness round (default: min(NUM_SAMPLES, 500)).",
    )
    parser.add_argument(
        "--max-sampling-attempts",
        type=int,
        default=None,
        help=(
            "Maximum raw samples allowed when --unique is used "
            "(default: max(1000, 100 * NUM_SAMPLES))."
        ),
    )
    return parser


def run_from_args(args: argparse.Namespace) -> None:
    model_kwargs = {key: getattr(args, key) for key in ["beam_size", "seed", "num_workers"]}
    print_samples(
        model_dir=args.MODEL_DIR,
        num_samples=args.NUM_SAMPLES,
        unique=args.unique,
        unique_batch_size=args.unique_batch_size,
        max_sampling_attempts=args.max_sampling_attempts,
        **{key: value for (key, value) in model_kwargs.items() if value is not None},
    )


def main() -> None:
    supress_tensorflow_warnings()
    setup_logging()

    run_from_args(get_argparser().parse_args())


if __name__ == "__main__":
    main()
