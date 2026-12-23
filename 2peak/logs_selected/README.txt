Training logs of the checkpoints in ../model, copied out of the 2026-09-18 weight grids
(see ../model/provenance.json, which records the md5 of each deployed checkpoint).

Each network was trained once per cell of the (w_peak-wavelength, w_peak-intensity)
grid on data/cstdata_35547.npz (11,849 structures, three incidence angles averaged),
seed 42, 2000 epochs, w_generation 300, so the three networks come from three runs:

  DNN_FNN-t.txt      forward   w_peak-wavelength=0    w_peak-intensity=1    (weight_grid_runs/w0_1)
  DNN_tandem-t.txt   tandem    w_peak-wavelength=1    w_peak-intensity=0    (weight_grid_runs_tandem/w1_0, frozen forward w0_1)
  CVAE_2p-t.txt      CVAE      w_peak-wavelength=100  w_peak-intensity=0    (weight_grid_runs/w100_0)

These are the logs plot_loss_comparison_1x3.py plots (Supplementary Figure S3).
superseded_aug2026_10496/ holds the logs of the August 2026 models trained on the
10,496-sample dataset, which were replaced on 2026-09-18 and are no longer deployed.
Updated 2026-12-23.
