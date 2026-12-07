#!/bin/bash
# full_cross vs full_train with model diagnostics (order_kl, ctx_tv in curve.csv), every order, NK n=256 K=4, one seed,
# adv=ties, surrogate ratio_train, shared network of config_base (relu, adaptive depth: 3 x 100 for n=256, one-hot inputs,
# all layers trained).
# train=delta: sigma_T = sigma_G, so ratio_train = ratio_gen and full_train = full_cross: one job per order, run with the
# canonical names ratio_gen + full_cross.
# 2 x 2 + 2 = 6 jobs
#   bash launcher.sh diag --gputype v100 --param_grid grids/param_grid_diag.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[gen_order:train_order:surrogate:kl]="sigma:sigma:ratio_train:full_cross;sigma:sigma:ratio_train:full_train;delta:sigma:ratio_train:full_cross;delta:sigma:ratio_train:full_train;sigma:delta:ratio_gen:full_cross;delta:delta:ratio_gen:full_cross"
