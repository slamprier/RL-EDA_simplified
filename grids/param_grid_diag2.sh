#!/bin/bash
# Full model diagnostics (diagnostics=true: order_kl, ctx_tv, H_cond, H_marg, TC, ctx_use, frac_decided, ll_best,
# dLL_gen/fresh_elite/rest, H_pos0..7, see utils/result_logger.py), NK n=256 K=4, one seed, adv=ties, surrogate ratio_train.
# Architectures:
#   share_params=true : config_base shared network (relu, 3 x 100 for n=256, one-hot inputs)
#   share_params=false: one network per variable, paper's standard version (Tanh, 2 hidden layers of 20: numberHiddenLayersG=1)
# x train_hidden true | false | input
# x orders: (sigma,sigma) and (delta,sigma) with the exact KL kl1 in ctx cross and train; (sigma,delta) and (delta,delta)
#   (train=delta: training contexts = generation contexts, so every KL context is the same: one job each)
#   (the runs of Dec. 2026 also had the reverse KLs, since removed)
# 2 x 3 x 6 = 36 jobs
#   bash launcher.sh diag2 --gputype v100 --param_grid grids/param_grid_diag2.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[share_params:numberHiddenLayersG]="true:-1;false:1"
parametres[train_hidden]="true;false;input"
parametres[surrogate]="ratio_train"
parametres[gen_order:train_order:kl1_est:kl1_ctx]="sigma:sigma:exact:cross;sigma:sigma:exact:train;delta:sigma:exact:cross;delta:sigma:exact:train;sigma:delta:exact:cross;delta:delta:exact:cross"
