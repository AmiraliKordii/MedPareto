
"""WP1-D: exact single-endpoint error-control audit."""

from pathlib import Path

import pandas as pd

from medpareto.verification import (
    DiscordanceDistribution,
    exact_rejection_probability,
)


def main():

    rows = []

    for direction, boundary in [
        ("acceptance", -0.03),
        ("reverse_violation", 0.03),
    ]:

        for n in [10, 20, 50]:
            for alpha in [0.01, 0.05]:
                for q in [
                    0.03, 0.05, 0.10,
                    0.20, 0.50, 1.0
                ]:

                    dist = DiscordanceDistribution(
                        delta=boundary,
                        q=q,
                    )

                    error = exact_rejection_probability(
                        n=n,
                        distribution=dist,
                        boundary=boundary,
                        alpha=alpha,
                    )

                    rows.append({
                        "direction": direction,
                        "n": n,
                        "alpha": alpha,
                        "true_delta": boundary,
                        "q": q,
                        "pi_plus": dist.pi_plus,
                        "pi_minus": dist.pi_minus,
                        "pi_zero": dist.pi_zero,
                        "type_one_error": error,
                        "error_to_alpha_ratio": error / alpha,
                        "inflation": error > alpha + 1e-12,
                    })

    df = pd.DataFrame(rows)

    output = (
        Path("results")
        / "wp1d_exact_verification.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(output, index=False)

    print("\nMEDPARETO — WP1-D EXACT VERIFICATION")
    print("=" * 50)

    print("Scenarios:", len(df))
    print("Inflated scenarios:", df["inflation"].sum())

    print(
        "Maximum error/alpha ratio:",
        df["error_to_alpha_ratio"].max(),
    )

    print("\nWorst-case scenarios:")

    print(
        df.sort_values(
            "error_to_alpha_ratio",
            ascending=False,
        ).head(10).to_string(index=False)
    )

    print("\nResults saved to:", output)

    if df["inflation"].any():
        raise SystemExit(
            "FAIL: Type I error inflation detected."
        )

    print(
        "\nPASS: No inflation in the tested scenarios."
    )


if __name__ == "__main__":
    main()
