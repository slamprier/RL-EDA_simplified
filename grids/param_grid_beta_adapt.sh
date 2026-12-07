#!/bin/bash
# Adaptive beta (PPO-KL rule, one beta per run, initialized at 1, x2 / /2 when the KL of the update is above
# 1.5 kl_target / below kl_target / 1.5, clamped to [0.01, 1000]) on one network per variable (paper's standard
# version: Tanh, 2 hidden layers of 20), the architecture where the update problems are the strongest.
# NK n=256 K=4, one seed, adv=ties, surrogate ratio_train, all the diagnostics.
# train_hidden true | input | false (false: control, already works with beta=1)
# x orders / KL: (sigma,sigma) and (delta,sigma) with full_cross and full_train, (sigma,delta) and (delta,delta)
# x kl_target 0.001 | 0.003 | 0.01 | 0.03   (reference beta=1 fixed: grid param_grid_diag2.sh)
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
parametres[gen_order:train_order:kl]="sigma:sigma:full_cross;sigma:sigma:full_train;delta:sigma:full_cross;delta:sigma:full_train;sigma:delta:full_cross;delta:delta:full_cross"
parametres[beta_mode]="adaptive"
parametres[kl_target]="0.001;0.003;0.01;0.03"
