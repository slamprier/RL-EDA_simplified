#!/bin/bash
# Controls of the pair grid (array 1936758), NK n=256 K=4, (sigma,sigma), shared net, onehot/softmax, ratio_train,
# adv=ties, full_train (kl1 exact pop, ctx train), seed 0.
# x train_hidden true | input
# x setups (kl2_beta = eta : kl2_kappa = kappa : no_context):
#   OR part alone, weight eta*kappa = 1 and 10 (marginal part eta = 0.01, 0.1: negligible)  0.01:100 ; 0.1:100
#   marginal part alone, small eta                                                         0.1:0 ; 1:0
#   no context at all (empty masks everywhere: product model learned by the same surrogate) 0:1:true
# 2 x 5 = 10 jobs
#   bash launcher.sh pair_ctrl --gputype v100 --param_grid grids/param_grid_pair_ctrl.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true;input"
parametres[gen_order:train_order]="sigma:sigma"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est:kl1_ctx]="1:fixed:pop:exact:train"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent]="fixed:pair:pop:0"
parametres[kl2_beta:kl2_kappa:no_context]="0.01:100:false;0.1:100:false;0.1:0:false;1:0:false;0:1:true"
