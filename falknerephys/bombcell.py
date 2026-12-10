"""
Bombcell (unit quality labels) on a Kilosort4/Phy folder. Results go to ``<phy>/bombcell/``.

The ``bombcell`` package (pinned 0.89) is imported inside each function, so importing this
module stays light. Read ``docs/reviews/2026-12-08-bombcell-pinning.md`` before changing how
Bombcell is run or its labels are read.
"""
import os

import numpy as np


def good_units(phy_path):
    """
    Units Bombcell labels GOOD, from the saved results in ``<phy_path>/bombcell/``.

    Note: these are positions in Bombcell's unit list, used as cluster IDs, as the code has
    always done. That is wrong when cluster IDs aren't 0..n-1 (architecture.md, step 1
    checklist: "Bombcell 'good' units selected by array position").
    """
    from bombcell import load_bc_results
    from bombcell.quality_metrics import get_quality_unit_type
    param, quality_metrics, _ = load_bc_results(os.path.join(phy_path, 'bombcell'))
    unit_type, unit_type_string = get_quality_unit_type(param, quality_metrics)
    return np.where(unit_type_string == 'GOOD')[0]


def run_bombcell(raw_path, meta_path, phy_path, ks_version=4, do_plots=True):
    """Run Bombcell on a Phy folder with its default parameters; results in ``<phy_path>/bombcell/``."""
    import bombcell
    bc_path = os.path.join(phy_path, 'bombcell')
    param = bombcell.get_default_parameters(phy_path,
                                            raw_file=raw_path,
                                            meta_file=meta_path,
                                            kilosort_version=ks_version)
    param['plotGlobal'] = do_plots
    quality_metrics, param, unit_type, unit_type_string = bombcell.run_bombcell(phy_path, bc_path, param)
    return quality_metrics, param, unit_type, unit_type_string


def compare_bombcell_manual(phy_path, ax=None):
    """Venn diagram of units labelled good by hand (``cluster_group.tsv``) and by Bombcell."""
    import matplotlib.pyplot as plt
    from falknerephys.io.spikes import load_phy
    from falknerephys.plotting import venn2
    if ax is None:
        ax = plt.gca()
    _, phy_info = load_phy(phy_path, return_table=True)
    man_good = phy_info[:, 0].astype(int)
    bc_good = good_units(phy_path)
    man_bc = set(man_good).intersection(set(bc_good))
    n_man, n_bc, n_both = len(man_good) - len(man_bc), len(bc_good) - len(man_bc), len(man_bc)
    venn2(n_man, n_bc, n_both, labels=('Manual', 'Bombcell'), ax=ax)
    return len(man_good), len(bc_good), n_both
