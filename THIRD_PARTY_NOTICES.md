# Third-party notices

This repository is released under the MIT License (see `LICENSE`). The files listed
below contain code adapted from other projects. That code stays under its original
license; where the upstream project ships a license text, it is in `third_party/`.

## scDEAL

- Source: https://github.com/OSU-BMBL/scDEAL, commit `c0efdbca505e99a6b0293163fdf487cc7a96d1ad`
- Copyright: the scDEAL authors (OSU-BMBL). The upstream LICENSE does not name a copyright holder.
- License: Apache License 2.0, see `third_party/scDEAL/LICENSE`
- Files:
  - `code/frameworks/scDeal/modules.py` (`AEBase`, `Predictor`, `PretrainedPredictor`, `DaNN`)
  - `code/frameworks/scDeal/scDEAL_utils.py` (`calculateKNNgraphDistanceMatrix`, `generateLouvainCluster`)
  - `code/frameworks/scDeal/DaNN/mmd.py` (`mmd_loss`, `mix_rbf_mmd2`, `_mix_rbf_kernel`, `_mmd2`)
  - `code/frameworks/scDeal/lightning_module.py` (DaNN training steps ported from `trainers.py`, `train_DaNN_model2`)
- Changes: reformatted, unused code removed, training loop ported to PyTorch Lightning.

scDEAL itself includes code from the following projects.

### scGNN

- Source: https://github.com/juexinwang/scGNN, commit `09ac50ba0a2bbf87535613a2d284872074804d02`
- Copyright (c) 2020, Juexin Wang
- License: MIT License, see `third_party/scGNN/LICENSE`
- Files: `code/frameworks/scDeal/scDEAL_utils.py` (`calculateKNNgraphDistanceMatrix`, `generateLouvainCluster`)

### MMD-GAN

- Source: https://github.com/OctoberChang/MMD-GAN, commit `1c4bb8fa184f6dc945b5d19ba35a755cccda99bb`
- Copyright (c) 2023, Wei-Cheng Chang
- License: BSD 3-Clause License, see `third_party/MMD-GAN/LICENSE`
- Files: `code/frameworks/scDeal/DaNN/mmd.py`

### PyTorch-VAE

- Source: https://github.com/AntixK/PyTorch-VAE, commit `a6896b944c918dd7030e7d795a8c13e5c6345ec7`
- Copyright Anand Krishnamoorthy Subramanian 2020
- License: Apache License 2.0, see `third_party/PyTorch-VAE/LICENSE`
- Files: `code/frameworks/scDeal/modules.py` (the autoencoder classes follow PyTorch-VAE's structure)

None of these projects ships a `NOTICE` file, so there is no additional notice text to reproduce.

## scATD

- Source: https://github.com/doriszmr/scATD, commit `a5f2a7f1df6d85c3f15becf98377c3db3c7b5826`;
  code and pretrained weights on figshare, doi:10.6084/m9.figshare.27908847
- Authors: the scATD authors (Murong Zhou, Zeyu Luo et al.)
- License: MIT declared by the authors on figshare and in `setup.py`; the repository has no
  LICENSE file, so confirmation from the authors is pending.
- Files: `code/frameworks/scATD/modules.py` (`Swish`, `ContinuousResidualVAE`,
  `VAEclassification`, `compute_gamma`, `mmd_loss`)

## Independent implementations (no third-party code)

`code/frameworks/SSDA4Drug/` and `code/frameworks/SCAD/` are independent implementations
written from the method descriptions in the papers:

- SSDA4Drug: Huang & Liu, Commun. Biol. 8, 530 (2025), doi:10.1038/s42003-025-07959-3;
  minimax entropy following Saito et al., ICCV 2019.
- SCAD: Zheng et al., Adv. Sci. 10, 2204113 (2023), doi:10.1002/advs.202204113.
