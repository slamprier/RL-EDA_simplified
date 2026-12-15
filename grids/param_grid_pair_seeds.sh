#!/bin/bash
# Robustness of the pair gain: NK n=256 K in {4, 8}, (sigma,sigma), shared net, onehot/softmax, ratio_train, adv=ties,
# train_hidden=true, seeds 0-2 (K=4 seed 0 repeats the pair grid: reproducibility check).
# x setups (kl1_ctx : eta : kappa : no_context): full_cross | full_train | full_train + pair eta 1, 10 (kappa 1) |
#   no context (product model learned by the same surrogate)
# 2 x 3 x 5 = 30 jobs
#   bash launcher.sh pair_seeds --gputype v100 --param_grid grids/param_grid_pair_seeds.sh

declare -A parametres

parametres[type_problem:dim]="NK:256"
parametres[type_instance]="4;8"
parametres[seed]="0;1;2"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[gen_order:train_order]="sigma:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent]="fixed:pair:pop:0"
parametres[kl1_ctx:kl2_beta:kl2_kappa:no_context]="cross:0:1:false;train:0:1:false;train:1:1:false;train:10:1:false;train:0:1:true"
