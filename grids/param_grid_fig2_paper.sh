#!/bin/bash
# Fig. 2 of the paper, paper architecture: to run with  --config config_paper_standard
# (one network per variable, Tanh, input -> 20 -> 20 -> output: numberHiddenLayersG=1 as the paper's code), NK n=256 K=4, one seed.
# adv=ties; surrogate x KL with the exact KL only (full_*, the k1_* variants collapse);
# train=delta: sigma_T = sigma_G, so ratio_train = ratio_gen and full_* = full_cross (canonical versions only).
# 22 variants x train_hidden {true, false, input} = 66 jobs  (input = paper's code: 20->20 layer frozen)
#   bash launcher.sh fig2_paper --gputype v100 --config config_paper_standard --param_grid grids/param_grid_fig2_paper.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[train_hidden]="true;false;input"
parametres[gen_order:train_order:surrogate:kl]="sigma:sigma:ratio_gen:full_cross;sigma:sigma:ratio_gen:full_gen;sigma:sigma:ratio_gen:full_train;sigma:sigma:ratio_train:full_cross;sigma:sigma:ratio_train:full_gen;sigma:sigma:ratio_train:full_train;sigma:sigma:log:full_cross;sigma:sigma:log:full_gen;sigma:sigma:log:full_train;delta:sigma:ratio_gen:full_cross;delta:sigma:ratio_gen:full_gen;delta:sigma:ratio_gen:full_train;delta:sigma:ratio_train:full_cross;delta:sigma:ratio_train:full_gen;delta:sigma:ratio_train:full_train;delta:sigma:log:full_cross;delta:sigma:log:full_gen;delta:sigma:log:full_train;sigma:delta:ratio_gen:full_cross;sigma:delta:log:full_cross;delta:delta:ratio_gen:full_cross;delta:delta:log:full_cross"
