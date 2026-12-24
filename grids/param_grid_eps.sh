#!/bin/bash
# Probability floor epsilon = 1/N (the margins of UMDA / PBIL) instead of 0.001: after convergence about one bit per
# individual is still resampled, against 0.06 (N 60) to 0.26 (N 256) with 0.001.
# (sigma,sigma), lr 1e-3: full_cross, full_train, full_train + OR (abs, weight 10, marg_w 0, pair_ctx random), no_context.
# Problems: TRAP-5 60 / 120, HIFF 64 / 128, NK 256 K8, PUBOi 256 t0; epsilon coupled with the problem (1/N).
# The epsilon = 0.001 references are in the grids blocks (TRAP, HIFF) and lambda (NK, PUBOi; lambda 10): all other
# parameters are identical (onehot (+-1), shared net, softmax, ratio_train, adv=ties, train_hidden=true, KL1 exact on
# the population (beta 1), lambda 10, nb_train 50, budget 20000, seed 0).
# 6 x 4 = 24 jobs
#   bash launcher.sh eps --gputype v100 --param_grid grids/param_grid_eps.sh

declare -A parametres

parametres[type_problem:dim:type_instance:epsilon]="TRAP:60:5:0.0166666667;TRAP:120:5:0.0083333333;HIFF:64:0:0.015625;HIFF:128:0:0.0078125;NK:256:8:0.00390625;QUBO:256:0:0.00390625"
parametres[kl1_ctx:kl2_beta:no_context]="cross:0:false;train:0:false;train:10:false;train:0:true"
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
