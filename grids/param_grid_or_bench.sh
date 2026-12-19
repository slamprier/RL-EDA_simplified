#!/bin/bash
# Benchmark of the OR consistency term (kl2_est=pair, marg_w=0, or_mode=abs, weight 10, pair_ctx=random) against
# full_cross, full_train and no_context, for the 4 order configurations, on many problems.
# Shared net, onehot/softmax, ratio_train, adv=ties, train_hidden=true, KL1 = exact KL on the population (beta 1).
# Problems (22): NK n in {64, 128, 256} x K in {1, 2, 4, 8} | NK3 (ternary) n in {64, 128} x K in {2, 4}
#                | PUBOi (type_problem QUBO) n in {64, 128, 256} x t in {0, 3}
# Setups (11), as gen_order : train_order : kl1_ctx : kl2_beta : no_context
#   (sigma,sigma): cross | train | train + OR      (sigma,delta): train (= cross) | train + OR
#   (delta,sigma): cross | train | train + OR      (delta,delta): train (= cross) | train + OR
#   no_context (product model, order-free; run once in (sigma,sigma))
# Seeds 0-2.
# 22 x 11 x 3 = 726 jobs
#   bash launcher.sh or_bench --gputype v100 --param_grid grids/param_grid_or_bench.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:64:1;NK:64:2;NK:64:4;NK:64:8;NK:128:1;NK:128:2;NK:128:4;NK:128:8;NK:256:1;NK:256:2;NK:256:4;NK:256:8;NK3:64:2;NK3:64:4;NK3:128:2;NK3:128:4;QUBO:64:0;QUBO:64:3;QUBO:128:0;QUBO:128:3;QUBO:256:0;QUBO:256:3"
parametres[gen_order:train_order:kl1_ctx:kl2_beta:no_context]="sigma:sigma:cross:0:false;sigma:sigma:train:0:false;sigma:sigma:train:10:false;sigma:delta:train:0:false;sigma:delta:train:10:false;delta:sigma:cross:0:false;delta:sigma:train:0:false;delta:sigma:train:10:false;delta:delta:train:0:false;delta:delta:train:10:false;sigma:sigma:train:0:true"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="fixed:pair:pop:0:1:0:abs:random"
parametres[seed]="0;1;2"
