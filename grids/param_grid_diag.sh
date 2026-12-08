#!/bin/bash
# exact KL kl1 in ctx cross vs train with model diagnostics (order_kl, ctx_tv in curve.csv), every order, NK n=256 K=4, one seed,
# adv=ties, surrogate ratio_train, shared network of config_base (relu, adaptive depth: 3 x 100 for n=256, one-hot inputs,
# all layers trained).
# train=delta: sigma_T = sigma_G, so ratio_train = ratio_gen and ctx train = cross: one job per order, run with the
# canonical names ratio_gen + cross.
# 2 x 2 + 2 = 6 jobs
#   bash launcher.sh diag --gputype v100 --param_grid grids/param_grid_diag.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[gen_order:train_order:surrogate:kl1_est:kl1_ctx]="sigma:sigma:ratio_train:exact:cross;sigma:sigma:ratio_train:exact:train;delta:sigma:ratio_train:exact:cross;delta:sigma:ratio_train:exact:train;sigma:delta:ratio_gen:exact:cross;delta:delta:ratio_gen:exact:cross"
