"""Physical constants and fixed labels."""

KB_EV = 8.617333262e-5          # Boltzmann constant, eV/K
ELEMENTS = ["Ba", "Zr", "Y", "O", "H"]
GPUMD_GROUP = {s: i for i, s in enumerate(ELEMENTS)}      # Ba=0 ... H=4
LAMMPS_TYPE = {s: i + 1 for i, s in enumerate(ELEMENTS)}  # Ba=1 ... H=5
MODELS = ["nep", "mace", "sevennet"]
LABELS = {"nep": "NEP", "mace": "MACE", "sevennet": "SevenNet"}
STATES = {"pt": "Pre-trained", "ft": "Fine-tuned"}
