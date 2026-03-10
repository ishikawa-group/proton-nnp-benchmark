#!/usr/bin/env python3
"""
Usage:
  From ugly VASP OUTCAR format to NEP dataset for train GPUMD dataset (including train.in and test.in-- if one dont need, just set it equal 0)
  Requirement: Numpy, random
  Ref (get data from OUTCAR):
  dpdata: https://github.com/deepmodeling/dpdata/blob/master/dpdata/vasp/outcar.py
  
"""
import os
import sys
import warnings
import numpy as np
import random
from pathlib import Path


class vasp2nep:
    def __init__(
        self,
        criterion="OUTCAR",
        test_data_frames=0,
        path="results/03_vasp/tasks",
        config_type=True,
        include_VDW=True,
        if_virial=True,
        if_weight=True,
        weight_value=1.0,
        seed=1000,
    ):
        self.filename_flag = criterion
        self.path = path
        self.dataset_config_type = config_type
        self.include_virials = if_virial
        self.include_weight = if_weight
        self.weight_value = weight_value
        self.test_data_frames = test_data_frames
        self.include_VDW = include_VDW
        self.seed = seed

    def get_outcar_file_name(self):
        outcar_file_name = []
        dirs_file_name = []
        num_outcar_file = 0

        for root, dirs, file_lists in os.walk(self.path):
            for file_list in file_lists:
                if self.filename_flag in file_list:
                    num_outcar_file += 1
                    dirs_file_name.append(os.path.basename(root))
                    outcar_file_name.append(os.path.join(root, file_list))

        print(f"\n************* Found {num_outcar_file} OUTCAR files *************\n")
        self.total_frame = num_outcar_file
        self.outcar_name = np.array(outcar_file_name)
        self.dirs_file_name = np.array(dirs_file_name)

    def system_info(self, lines, type_idx_zero=True):
        self.atom_nums = None
        self.atom_names = []
        self.atom_types = []

        for ii in lines:
            if "TITEL" in ii:
                _ii = ii.split()[3]
                if "_" in _ii:
                    self.atom_names.append(_ii.split("_")[0])
                else:
                    self.atom_names.append(_ii)
            if "ions per type" in ii:
                atom_nums = [int(s) for s in ii.split()[4:]]
                if self.atom_nums is None:
                    self.atom_nums = atom_nums
                else:
                    assert self.atom_nums == atom_nums, "inconsistent atom counts in OUTCAR"

        self.atom_names = self.atom_names[: len(self.atom_nums)]
        for idx, ii in enumerate(self.atom_nums):
            for jj in range(ii):
                self.atom_types.append(idx if type_idx_zero else idx + 1)

        self.total_atom_nums = sum(self.atom_nums)
        self.atom_names = np.array(self.atom_names)
        self.atom_types = np.array(self.atom_types)
        self.atom_type_lists = self.atom_names[self.atom_types]

    def write_2nep_every_frame(self, file_name, data_train):
        with open(file_name, mode="w") as fd:
            fd.write(data_train)

    def output2nep(self, train_filename="train.xyz", test_filename="test.xyz"):
        converge_flag = "The electronic self-consistency was not achieved in"
        force_token = "TOTAL-FORCE (eV/Angst)"
        energy_token = "free  energy   TOTEN"
        energy_index = 4

        virial_token = "FORCE on cell =-STRESS"

        cell_token = "VOLUME and BASIS-vectors are now"
        cell_index = 5

        data_test = ""
        data_train = ""
        num_not_achieved = 0

        if self.test_data_frames:
            random.seed(self.seed)
            index = np.array(random.sample(range(1, self.total_frame), self.test_data_frames))

        for i, name in enumerate(self.outcar_name):
            with open(name, "r") as fd:
                lines = fd.readlines()
            print(f"***** Processing {name} *****")

            self.system_info(lines)
            coord_and_force = []
            cell = []
            outcar_data = ""
            self.cell = []
            self.virial = []
            self.coord_and_force = []
            self.energy = []
            not_converge_found = False

            for idx, context in enumerate(lines):
                if converge_flag in context:
                    warnings.warn(f"SCF not achieved in {name}")
                    not_converge_found = True
                    break
                elif cell_token in context:
                    for dd in range(3):
                        tmp_l = lines[idx + cell_index + dd]
                        try:
                            cell.append([np.float64(ss) for ss in tmp_l.replace("-", " -").split()[0:3]])
                        except Exception:
                            cell.append([0.0, 0.0, 100.0])
                    self.cell = np.array(cell)
                elif virial_token in context:
                    # Prefer the "Total" stress line in eV (XX YY ZZ XY YZ ZX).
                    for jj in range(idx, min(idx + 40, len(lines))):
                        if lines[jj].lstrip().startswith("Total"):
                            parts = lines[jj].split()
                            try:
                                self.virial = np.array([float(parts[k]) for k in range(1, 7)])
                            except (ValueError, IndexError):
                                warnings.warn(f"Malformed Total stress line in {name}")
                                self.virial = []
                            break
                elif force_token in context:
                    for jj in range(idx + 2, idx + 2 + self.total_atom_nums):
                        info = [float(ss) for ss in lines[jj].split()]
                        coord_and_force.append(info[0:6])
                    self.coord_and_force = np.array(coord_and_force)
                elif energy_token in context:
                    self.energy = np.float64(context.strip().split()[energy_index])

            if not_converge_found:
                num_not_achieved += 1
                continue

            outcar_data += f"{self.total_atom_nums}\n"
            outcar_data += 'Lattice="'
            for aa in range(3):
                if aa == 2:
                    outcar_data += '{0:10.9f} {1:10.9f} {2:10.9f}" '.format(*self.cell[aa])
                else:
                    outcar_data += "{0:10.9f} {1:10.9f} {2:10.9f} ".format(*self.cell[aa])

            outcar_data += "Energy={0:10.9f} ".format(self.energy)
            outcar_data += "Properties=species:S:1:pos:R:3:force:R:3 "

            if self.include_virials and len(self.virial) == 6:
                # Expand 6 stress components to 3x3 virial tensor (row-major).
                outcar_data += (
                    'Virial="{0:10.8f} {1:10.8f} {2:10.8f} {3:10.8f} {4:10.8f} {5:10.8f} '
                    '{6:10.8f} {7:10.8f} {8:10.8f}" '
                ).format(
                    self.virial[0],  # xx
                    self.virial[3],  # xy
                    self.virial[5],  # xz
                    self.virial[3],  # yx
                    self.virial[1],  # yy
                    self.virial[4],  # yz
                    self.virial[5],  # zx
                    self.virial[4],  # zy
                    self.virial[2],  # zz
                )
            outcar_data += 'pbc="T T T"'

            if self.dataset_config_type:
                outcar_data += f" Config_type={self.dirs_file_name[i]}"
            outcar_data += f" weight={self.weight_value}\n"

            for kk in range(self.total_atom_nums):
                outcar_data += "{0} {1:15.8f} {2:15.8f} {3:15.8f} {4:15.8f} {5:15.8f} {6:15.8f}\n".format(
                    self.atom_type_lists[kk], *self.coord_and_force[kk]
                )

            if self.test_data_frames and (i in index):
                data_test += outcar_data
            else:
                data_train += outcar_data

        if self.test_data_frames:
            self.write_2nep_every_frame(test_filename, data_test)
            print(f"Finally got {len(index)} frames in {test_filename}")

        frames = self.total_frame - self.test_data_frames - num_not_achieved
        self.write_2nep_every_frame(train_filename, data_train)
        print(f"Finally got {frames} frames in {train_filename}")


def main():
    # CLI: python 00_get_nep_dataset.py [outcar_path] [train_out] [test_out]
    outcar_path = sys.argv[1] if len(sys.argv) > 1 else "../01_vasp/4_single_point_tasks"
    out_file_train = sys.argv[2] if len(sys.argv) > 2 else "train.xyz"
    out_file_test = sys.argv[3] if len(sys.argv) > 3 else "test.xyz"
    for f in (out_file_train, out_file_test):
        if os.path.exists(f):
            os.remove(f)

    dataset = vasp2nep(
        criterion="OUTCAR",
        test_data_frames=50,
        path=outcar_path,
        config_type=True,
        include_VDW=True,
        if_virial=True,
        if_weight=True,
        weight_value=1.0,
        seed=1000,
    )
    dataset.get_outcar_file_name()
    dataset.output2nep(train_filename=out_file_train, test_filename=out_file_test)
    print("Done.")


if __name__ == "__main__":
    main()
