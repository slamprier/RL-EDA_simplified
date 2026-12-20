#!/bin/bash
# Input encoding of the binary variables (onehot: one-hot in {-1,+1}, unknown -> 0, i.e. unknown = midpoint of the two
# values at the first linear layer | onehot01: one-hot in {0,1}, unknown -> 0, gives a presence signal) x learning
# rate (1e-3, 3e-3), for full_cross, full_train, full_train + OR (abs, weight 10, marg_w 0, pair_ctx random) and
# no_context (all-zero input whatever the encoding: run in onehot only).
# (sigma,sigma), shared net, softmax, ratio_train, adv=ties, train_hidden=true, KL1 exact on the population (beta 1).
# Problems (5): NK 128 K8, NK 256 K4, NK 256 K8, PUBOi 256 t0, NK3 128 K4 (ternary: onehot01 is a reparametrization of
# onehot, control). Seed 0.
# 5 x 7 x 2 = 70 jobs
#   bash launcher.sh enc_lr --gputype v100 --param_grid grids/param_grid_enc_lr.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:128:8;NK:256:4;NK:256:8;QUBO:256:0;NK3:128:4"
parametres[kl1_ctx:kl2_beta:no_context:input_encoding]="cross:0:false:onehot;cross:0:false:onehot01;train:0:false:onehot;train:0:false:onehot01;train:10:false:onehot;train:10:false:onehot01;train:0:true:onehot"
parametres[learning_rate]="0.001;0.003"
parametres[gen_order:train_order]="sigma:sigma"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1"
parametres[train_hidden]="true"
parametres[kl1_beta:kl1_mode:kl1_data:kl1_est]="1:fixed:pop:exact"
parametres[kl2_mode:kl2_est:kl2_data:kl2_ent:kl2_kappa:kl2_marg_w:kl2_or_mode:kl2_pair_ctx]="fixed:pair:pop:0:1:0:abs:random"
parametres[seed]="0"
