#!/bin/bash
# Same as param_grid_diag.sh but with train_hidden=false: shared network of config_base (relu, 3 x 100 for n=256,
# one-hot inputs), only the output layer is trained (input and hidden layers frozen at their random init).
# exact KL kl1 in ctx cross vs train with model diagnostics (order_kl, ctx_tv in curve.csv), every order, NK n=256 K=4, one seed,
# adv=ties, surrogate ratio_train.
# train=delta: sigma_T = sigma_G, so ctx train = cross: one job per order.
# 2 x 2 + 2 = 6 jobs
#   bash launcher.sh diag_frozen --gputype v100 --param_grid grids/param_grid_diag_frozen.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[train_hidden]="false"
parametres[gen_order:train_order:surrogate:kl1_est:kl1_ctx]="sigma:sigma:ratio_train:exact:cross;sigma:sigma:ratio_train:exact:train;delta:sigma:ratio_train:exact:cross;delta:sigma:ratio_train:exact:train;sigma:delta:ratio_train:exact:cross;delta:delta:ratio_train:exact:cross"
