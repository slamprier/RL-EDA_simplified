#!/bin/bash
# Fig. 2 of the paper, paper architecture: to run with  --config config_paper_standard
# (one network per variable, Tanh, input -> 20 -> 20 -> output: numberHiddenLayersG=1 as the paper's code), NK n=256 K=4, one seed.
# adv=ties; surrogate x context of the exact KL kl1 (cross, gen, train; the k1 variants collapse);
# train=delta: sigma_T = sigma_G, so ratio_train = ratio_gen and every KL context = cross (canonical versions only).
# 22 variants x train_hidden {true, false, input} = 66 jobs  (input = paper's code: 20->20 layer frozen)
#   bash launcher.sh fig2_paper --gputype v100 --config config_paper_standard --param_grid grids/param_grid_fig2_paper.sh

declare -A parametres

parametres[type_problem:dim:type_instance]="NK:256:4"
parametres[seed]="0"
parametres[adv]="ties"
parametres[train_hidden]="true;false;input"
parametres[gen_order:train_order:surrogate:kl1_est:kl1_ctx]="sigma:sigma:ratio_gen:exact:cross;sigma:sigma:ratio_gen:exact:gen;sigma:sigma:ratio_gen:exact:train;sigma:sigma:ratio_train:exact:cross;sigma:sigma:ratio_train:exact:gen;sigma:sigma:ratio_train:exact:train;sigma:sigma:log:exact:cross;sigma:sigma:log:exact:gen;sigma:sigma:log:exact:train;delta:sigma:ratio_gen:exact:cross;delta:sigma:ratio_gen:exact:gen;delta:sigma:ratio_gen:exact:train;delta:sigma:ratio_train:exact:cross;delta:sigma:ratio_train:exact:gen;delta:sigma:ratio_train:exact:train;delta:sigma:log:exact:cross;delta:sigma:log:exact:gen;delta:sigma:log:exact:train;sigma:delta:ratio_gen:exact:cross;sigma:delta:log:exact:cross;delta:delta:ratio_gen:exact:cross;delta:delta:log:exact:cross"
