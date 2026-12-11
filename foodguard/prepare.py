"""Create the stratified split used by every model."""

import argparse
from pathlib import Path

from foodguard.data import create_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover fruit images and write a 70/15/15 split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split-path", type=Path, default=Path("data/splits/split.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Replace an existing split file.")
    parser.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Do not open every image while building the split.",
    )
    args = parser.parse_args()
    try:
        result = create_split(
            args.data_dir,
            args.split_path,
            args.seed,
            check_images=not args.skip_image_check,
            force=args.force,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    for note in result["notes"]:
        print(note)
    print(result["table"])
    sizes = result["sizes"]
    print(
        f"Split sizes: train {sizes['train']}, validation {sizes['val']}, test {sizes['test']}"
    )
    rejected = result["rejected"]
    if rejected:
        print(f"Rejected {len(rejected)} unreadable image(s). See {args.split_path}.")
    print(f"Wrote {result['split_path']}")


if __name__ == "__main__":
    main()
