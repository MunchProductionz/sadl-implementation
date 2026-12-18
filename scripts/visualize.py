"""Build a standalone training dashboard from saved comparison results."""

import argparse
from importlib.resources import files
from pathlib import Path

from sadl.visualization.results import ComparisonResults


def main() -> None:
    """Validate the results and embed them in the offline HTML template."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("outputs/comparison/results/results.json")
    )
    parser.add_argument(
        "--output", type=Path, help="Defaults to visualization/dashboard.html in the experiment directory"
    )
    arguments = parser.parse_args()

    results_path = arguments.results
    results = ComparisonResults.model_validate_json(results_path.read_bytes())
    template = files("sadl.visualization").joinpath("dashboard.html").read_text(encoding="utf-8")
    embedded_results = results.model_dump_json().replace("<", "\\u003c")
    dashboard = template.replace("<!-- RESULTS -->", embedded_results)
    experiment_directory = results_path.parent
    if experiment_directory.name == "results":
        experiment_directory = experiment_directory.parent
    output_path = arguments.output or experiment_directory / "visualization" / "dashboard.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(dashboard, encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
