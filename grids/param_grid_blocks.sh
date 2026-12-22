#!/bin/bash
# Problems where a product model fails by construction: TRAP (concatenated deceptive trap-5, N 60 / 120 / 240) and
# HIFF (N 64 / 128 / 256), positions permuted per instance (environment/blocks.py).
# (sigma,sigma): full_cross, full_train, full_train + OR (abs, weight 10, marg_w 0, pair_ctx random) and no_context,
#   x lr 1e-3 / 3e-3;
# (delta,delta): OR and full_cross (= full_train in delta delta), lr 1e-3;
# UMDA and PBIL (mu 3, rho 0.1) as product-model references.
# onehot (+-1), shared net, softmax, ratio_train, adv=ties, train_hidden=true, KL1 exact on the population (beta 1),
# lambda 10, nb_train 50, budget 20000 (curve.csv also gives 10000). Seed 0.
# 6 x 12 = 72 jobs
#   bash launcher.sh blocks --gputype v100 --param_grid grids/param_grid_blocks.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="TRAP:60:5;TRAP:120:5;TRAP:240:5;HIFF:64:0;HIFF:128:0;HIFF:256:0"
parametres[type_strategy:gen_order:train_order:kl1_ctx:kl2_beta:no_context:learning_rate]="RL-EDA:sigma:sigma:cross:0:false:0.001;RL-EDA:sigma:sigma:cross:0:false:0.003;RL-EDA:sigma:sigma:train:0:false:0.001;RL-EDA:sigma:sigma:train:0:false:0.003;RL-EDA:sigma:sigma:train:10:false:0.001;RL-EDA:sigma:sigma:train:10:false:0.003;RL-EDA:sigma:sigma:train:0:true:0.001;RL-EDA:sigma:sigma:train:0:true:0.003;RL-EDA:delta:delta:train:10:false:0.001;RL-EDA:delta:delta:cross:0:false:0.001;UMDA:sigma:sigma:train:0:false:0.001;PBIL:sigma:sigma:train:0:false:0.001"
parametres[budget]="20000"
parametres[input_encoding]="onehot"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="fixed:pair:pop:0:1:0:abs:random"
parametres[seed]="0"
