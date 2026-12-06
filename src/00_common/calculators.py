"""ASE calculators of the three NNPs (static errors and NNP NEB)."""
from parameters import FINETUNE


def calculator(case, model_file):
    """Calculator for a case such as nep_ft, mace_pt or sevennet_ft_s2."""
    kind = case.split("_")[0]
    if kind == "nep":
        from calorine.calculators import CPUNEP
        return CPUNEP(model_file)
    if kind == "mace":
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=model_file, device="cuda",
                              default_dtype=FINETUNE["mace"]["default_dtype"])
    if kind == "sevennet":
        from sevenn.calculator import SevenNetCalculator
        return SevenNetCalculator(model=model_file, modal=FINETUNE["sevennet"]["modal"])
    raise ValueError(case)
