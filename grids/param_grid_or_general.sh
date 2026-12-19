#!/bin/bash
# Generality grid for the OR consistency term (kl2_est=pair, marg_w=0, or_mode=abs, beta 10, pair_ctx=random) vs
# full_train, full_cross and no_context, on many problems and the 4 order configurations.
# Problems: NK N{64,128,256} x K{1,2,4,8} (12) | NK3 N{64,128,256} x K{1,2,4,8} (12) | PUBOi (QUBO) N{64,128,256} x t{0..5} (18)
# Setups per problem (11): for each (gen_order, train_order) in (s,s) (s,d) (d,s) (d,d): OR random | train,
#   + cross for train_order = sigma (cross = train when train_order = delta), + no_context (product model, order-free).
# Shared net, onehot/softmax, ratio_train, adv=ties, train_hidden=true, kl1 exact pop beta 1, seed 0.
# 42 x 11 = 462 jobs
#   bash launcher.sh or_general --gputype v100 --param_grid grids/param_grid_or_general.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:64:1;NK:64:2;NK:64:4;NK:64:8;NK:128:1;NK:128:2;NK:128:4;NK:128:8;NK:256:1;NK:256:2;NK:256:4;NK:256:8;NK3:64:1;NK3:64:2;NK3:64:4;NK3:64:8;NK3:128:1;NK3:128:2;NK3:128:4;NK3:128:8;NK3:256:1;NK3:256:2;NK3:256:4;NK3:256:8;QUBO:64:0;QUBO:64:1;QUBO:64:2;QUBO:64:3;QUBO:64:4;QUBO:64:5;QUBO:128:0;QUBO:128:1;QUBO:128:2;QUBO:128:3;QUBO:128:4;QUBO:128:5;QUBO:256:0;QUBO:256:1;QUBO:256:2;QUBO:256:3;QUBO:256:4;QUBO:256:5"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="fixed:pair:pop:0:1:0:abs:random"
parametres[gen_order:train_order:kl1_ctx:kl2_beta:no_context]="sigma:sigma:train:10:false;sigma:sigma:train:0:false;sigma:sigma:cross:0:false;sigma:delta:train:10:false;sigma:delta:train:0:false;delta:sigma:train:10:false;delta:sigma:train:0:false;delta:sigma:cross:0:false;delta:delta:train:10:false;delta:delta:train:0:false;sigma:sigma:train:0:true"
