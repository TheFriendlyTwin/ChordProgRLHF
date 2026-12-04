"""Download the Chordonomicon dataset from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
import pandas as pd

DATASET_REPO_ID = "ailsntua/Chordonomicon"
DEFAULT_FILENAME = "Chordonomicon.csv"


def download_chordonomicon(
    output_dir: str | Path = "data/raw/chordonomicon",
    filename: str = DEFAULT_FILENAME,
    repo_id: str = DATASET_REPO_ID,
    repo_type: str = "dataset",
) -> Path:
    """Download the Chordonomicon dataset file from Hugging Face.

    Parameters
    ----------
    output_dir:
        Directory where the downloaded file will be stored.
    filename:
        Expected dataset filename inside the Hugging Face repository.
    repo_id:
        Hugging Face repository identifier.
    repo_type:
        Hugging Face repository type.

    Returns
    -------
    Path
        Local path to the downloaded dataset file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        local_dir=output_dir,
    )

    return Path(local_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the Chordonomicon dataset from Hugging Face."
    )
    parser.add_argument(
        "--output-dir",
        default="data/raw/chordonomicon",
        help="Directory where the dataset will be saved.",
    )
    parser.add_argument(
        "--filename",
        default=DEFAULT_FILENAME,
        help="Dataset filename in the Hugging Face repository.",
    )
    parser.add_argument(
        "--repo-id",
        default=DATASET_REPO_ID,
        help="Hugging Face repository identifier.",
    )
    args = parser.parse_args()

    dataset_path = download_chordonomicon(
        output_dir=args.output_dir,
        filename=args.filename,
        repo_id=args.repo_id,
    )

    print(f"Dataset downloaded to: {dataset_path}")


if __name__ == "__main__":
    main()
