"""Figure 3: O-H radial distribution functions from AIMD and the fine-tuned NNPs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

from rdf_panels import cli


def main(argv=None):
    cli(argv, "OH", (0.5, 6.0), "runs/figures/fig3_oh_rdf.png")


if __name__ == "__main__":
    main()
