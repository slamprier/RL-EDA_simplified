#!/bin/bash
# Optimizer of the updates on one network per variable (paper's standard version: Tanh, 2 hidden layers of 20), the
# architecture where the update problems are the strongest: does the too strong update (memorization of the lambda
# individuals at each generation) come from Adam re-created at each update (steps ~ lr whatever the gradient)?
# NK n=256 K=4, one seed, adv=ties, surrogate ratio_train, exact KL on the population in the cross context, beta = 1
# fixed (kl1 default), all the diagnostics.
# train_hidden true | input
# x orders (sigma,sigma), (delta,sigma), (sigma,delta), (delta,delta)
# x optimizer: adam_keep (Adam kept across the updates, lr 0.001) | sgd with lr 10 | 100 | 1000 (loss x number of runs;
#   at theta_old the median gradient is ~1e-5 per parameter, so lr = 100 gives first steps ~ those of Adam, 1e-3)
# (reference: optimizer=adam, grid param_grid_diag2.sh, share_params=false)
# 2 x 4 x 4 = 32 jobs
#   bash launcher.sh optim --gputype v100 --param_grid grids/param_grid_optim.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[diagnostics]="true"
parametres[surrogate]="ratio_train"
parametres[share_params:numberHiddenLayersG]="false:1"
parametres[train_hidden]="true;input"
parametres[gen_order:train_order]="sigma:sigma;delta:sigma;sigma:delta;delta:delta"
parametres[optimizer:learning_rate]="adam_keep:0.001;sgd:10;sgd:100;sgd:1000"
