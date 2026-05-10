"""Top-level entry point — pointer to the per-pipeline scripts."""

PIPELINES = [
    "python -m actuarial_loss_estimation.pipelines.build_features",
    "python -m actuarial_loss_estimation.pipelines.train_baseline",
    "python -m actuarial_loss_estimation.pipelines.train_lightgbm",
]


def main() -> None:
    print("actuarial-loss-estimation\n")
    print("Available pipelines:")
    for cmd in PIPELINES:
        print(f"  {cmd}")
    print("\nAdd --help to any pipeline for options.")


if __name__ == "__main__":
    main()
