#!/bin/bash
# Adaptive beta of the KL term kl1 (kl1_mode=adaptive: PPO-KL rule, one beta per run, initialized at 1, x2 / /2 when the
# KL of the update is above 1.5 kl1_target / below kl1_target / 1.5, clamped to [0.01, 1000]) on one network per variable (paper's standard
# version: Tanh, 2 hidden layers of 20), the architecture where the update problems are the strongest.
# NK n=256 K=4, one seed, adv=ties, surrogate ratio_train, all the diagnostics.
# train_hidden true | input | false (false: control, already works with beta=1)
# x orders / KL (exact on the population): (sigma,sigma) and (delta,sigma) with ctx cross and train, (sigma,delta) and (delta,delta)
# x kl1_target 0.001 | 0.003 | 0.01 | 0.03   (reference beta=1 fixed: grid param_grid_diag2.sh)
# 3 x 6 x 4 = 72 jobs
#   bash launcher.sh beta_adapt --gputype v100 --param_grid grids/param_grid_beta_adapt.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[share_params:numberHiddenLayersG]="false:1"
parametres[train_hidden]="true;input;false"
parametres[surrogate]="ratio_train"
parametres[gen_order:train_order:kl1_est:kl1_ctx]="sigma:sigma:exact:cross;sigma:sigma:exact:train;delta:sigma:exact:cross;delta:sigma:exact:train;sigma:delta:exact:cross;delta:delta:exact:cross"
parametres[kl1_mode]="adaptive"
parametres[kl1_target]="0.001;0.003;0.01;0.03"
