#!/bin/bash
# Constant weight of the OR term (kl2_beta 1 / 3 / 30) at budget 20000: does the best weight depend on the budget?
# (constant weight: the scores at 5000 / 10000 / 20000 evaluations are read on the same run).
# full_train + OR (abs, marg_w 0, pair_ctx random), (sigma,sigma), lr 1e-3, epsilon 0.001.
# Problems: NK 256 K4, NK 256 K8, PUBOi 256 t0, HIFF 128.
# The weight 10 (and cross / train / no_context) references are in the grids lambda (NK, PUBOi; lambda 10) and blocks
# (HIFF): all other parameters are identical (onehot (+-1), shared net, softmax, ratio_train, adv=ties,
# train_hidden=true, KL1 exact on the population (beta 1), lambda 10, nb_train 50, seed 0).
# 4 x 3 = 12 jobs
#   bash launcher.sh or_beta --gputype v100 --param_grid grids/param_grid_or_beta.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4;NK:256:8;QUBO:256:0;HIFF:128:0"
parametres[kl2_beta]="1;3;30"
parametres[kl1_ctx:no_context]="train:false"
parametres[epsilon]="0.001"
parametres[learning_rate]="0.001"
parametres[budget]="20000"
parametres[lambda_:nb_train:log_every]="10:50:100"
parametres[gen_order:train_order]="sigma:sigma"
parametres[input_encoding]="onehot"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="fixed:pair:pop:0:1:0:abs:random"
parametres[seed]="0"
