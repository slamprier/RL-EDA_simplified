#!/bin/bash
# KL on fresh samples only: a single KL term kl1 = k1 estimate on kl1_M = 100 fresh samples of pi_old (drawn with
# gen_order), no term on the population (kl2 off), no exact KL. NK n=256 K=4, one seed, adv=ties, surrogate
# ratio_train, all the diagnostics.
# architectures: shared network (config_base) | one network per variable (2 x 20 Tanh) x train_hidden true | input | false
# x orders / context: (sigma,sigma) and (delta,sigma) with kl1_ctx cross and gen; (sigma,delta) and (delta,delta)
#   (train=delta: cross = gen, one job each)
# x beta: fixed 1 | adaptive (initialized at 1) with kl1_target 0.001 | 0.003 | 0.01 | 0.03
# (references with the exact KL on the population: grids param_grid_diag2.sh, param_grid_beta_adapt.sh)
# 6 x 6 x 5 = 180 jobs
#   bash launcher.sh fresh_k1 --gputype v100 --param_grid grids/param_grid_fresh_k1.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="true:-1;false:1"
parametres[train_hidden]="true;input;false"
parametres[kl1_data:kl1_est:kl1_M]="fresh:k1:100"
parametres[gen_order:train_order:kl1_ctx]="sigma:sigma:cross;sigma:sigma:gen;delta:sigma:cross;delta:sigma:gen;sigma:delta:cross;delta:delta:cross"
parametres[kl1_mode:kl1_target]="fixed:0.01;adaptive:0.001;adaptive:0.003;adaptive:0.01;adaptive:0.03"
