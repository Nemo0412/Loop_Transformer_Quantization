# J_t contraction on Ouro-1.4B

seq 512, calib 4, eval 8, probes 3, ranks [32, 128].

## Jacobian

| quant | loop | probe gain | tang gain | cos to ref | error-dir gain |
|---|---:|---:|---:|---:|---:|
| FP | 1 | 9.784 | 9.059 | 0.072 | nan |
| FP | 2 | 1.883 | 1.810 | 0.438 | nan |
| FP | 3 | 1.355 | 1.343 | 0.781 | nan |
| FP | 4 | 1.229 | 1.224 | 1.000 | nan |
| FP | 5 | 1.181 | 1.175 | 0.728 | nan |
| FP | 6 | 1.255 | 1.249 | 0.739 | nan |
| FP | 7 | 1.196 | 1.190 | 0.756 | nan |
| FP | 8 | 1.123 | 1.117 | 0.862 | nan |
| INT8 | 1 | 9.739 | 9.003 | 0.072 | nan |
| INT8 | 2 | 1.887 | 1.813 | 0.437 | 1.172 |
| INT8 | 3 | 1.356 | 1.344 | 0.780 | 0.955 |
| INT8 | 4 | 1.230 | 1.224 | 1.000 | 0.800 |
| INT8 | 5 | 1.179 | 1.173 | 0.728 | 0.903 |
| INT8 | 6 | 1.254 | 1.248 | 0.740 | 0.924 |
| INT8 | 7 | 1.196 | 1.190 | 0.757 | 1.011 |
| INT8 | 8 | 1.122 | 1.117 | 0.862 | 1.044 |
| INT4 | 1 | 9.769 | 8.939 | 0.056 | nan |
| INT4 | 2 | 1.979 | 1.897 | 0.406 | 1.089 |
| INT4 | 3 | 1.460 | 1.448 | 0.770 | 0.758 |
| INT4 | 4 | 1.341 | 1.335 | 1.000 | 0.726 |
| INT4 | 5 | 1.237 | 1.231 | 0.650 | 0.789 |
| INT4 | 6 | 1.258 | 1.252 | 0.698 | 0.732 |
| INT4 | 7 | 1.179 | 1.173 | 0.738 | 0.758 |
| INT4 | 8 | 1.230 | 1.224 | 0.858 | 0.781 |

## Loop-end blocks, last loop

| quant | method | err rms | ppl | ppl on FP | prop gain |
|---|---|---:|---:|---:|---:|
| INT8 | none | 0.0470 | 16.50 | 16.52 | 1.021 |
| INT8 | scalar_0.1 | 0.2029 | 16.74 | 16.71 | 0.813 |
| INT8 | bias | 0.0485 | 16.54 | 16.56 | 1.018 |
| INT8 | subspace_r32 | 0.5704 | 37.26 | 37.24 | 0.878 |
| INT8 | subspace_r128 | 0.7196 | 73.21 | 72.91 | 0.757 |
| INT8 | oracle_0.5 | 0.0066 | 16.52 | 16.52 | 0.235 |
| INT8 | oracle_1 | 0.0000 | 16.52 | 16.52 | nan |
| INT8 | dynamics_r32 | 0.0469 | 16.50 | 16.52 | 1.042 |
| INT4 | none | 0.3468 | 19.37 | 16.52 | 0.789 |
| INT4 | scalar_0.1 | 0.3701 | 20.02 | 16.71 | 0.746 |
| INT4 | bias | 0.4186 | 21.26 | 19.53 | 0.943 |
| INT4 | subspace_r32 | 0.8968 | 212.34 | 134.68 | 0.864 |
| INT4 | subspace_r128 | 0.9725 | 670.10 | 430.59 | 0.863 |
| INT4 | oracle_0.5 | 0.1100 | 16.71 | 16.52 | 0.246 |
| INT4 | oracle_1 | 0.0000 | 16.52 | 16.52 | nan |
| INT4 | dynamics_r32 | 0.4252 | 21.39 | 20.87 | 0.970 |

## Error subspace

INT8 loop 1: error-energy in top 8/32/128 = 0.175/0.322/0.577  leak_r32=0.2301 cap_r32=0.322 leak_r128=0.3467 cap_r128=0.578
INT8 loop 2: error-energy in top 8/32/128 = 0.205/0.370/0.609  leak_r32=0.2299 cap_r32=0.370 leak_r128=0.3585 cap_r128=0.609
INT8 loop 3: error-energy in top 8/32/128 = 0.361/0.521/0.719  leak_r32=0.1743 cap_r32=0.522 leak_r128=0.3210 cap_r128=0.720
INT8 loop 4: error-energy in top 8/32/128 = 0.411/0.606/0.783  leak_r32=0.1570 cap_r32=0.606 leak_r128=0.3065 cap_r128=0.783
INT8 loop 5: error-energy in top 8/32/128 = 0.420/0.620/0.788  leak_r32=0.1384 cap_r32=0.621 leak_r128=0.3015 cap_r128=0.789
INT8 loop 6: error-energy in top 8/32/128 = 0.475/0.664/0.819  leak_r32=0.1329 cap_r32=0.664 leak_r128=0.3051 cap_r128=0.820
INT8 loop 7: error-energy in top 8/32/128 = 0.536/0.705/0.846  leak_r32=0.1228 cap_r32=0.705 leak_r128=0.2959 cap_r128=0.846
INT8 loop 8: error-energy in top 8/32/128 = 0.542/0.719/0.859  leak_r32=0.1289 cap_r32=0.720 leak_r128=0.2882 cap_r128=0.860
INT4 loop 1: error-energy in top 8/32/128 = 0.228/0.374/0.610  leak_r32=0.2541 cap_r32=0.374 leak_r128=0.3706 cap_r128=0.610
INT4 loop 2: error-energy in top 8/32/128 = 0.170/0.311/0.557  leak_r32=0.2609 cap_r32=0.311 leak_r128=0.3831 cap_r128=0.557
INT4 loop 3: error-energy in top 8/32/128 = 0.125/0.280/0.555  leak_r32=0.2116 cap_r32=0.280 leak_r128=0.3352 cap_r128=0.556
INT4 loop 4: error-energy in top 8/32/128 = 0.135/0.300/0.589  leak_r32=0.1937 cap_r32=0.300 leak_r128=0.3274 cap_r128=0.589
INT4 loop 5: error-energy in top 8/32/128 = 0.136/0.299/0.583  leak_r32=0.1980 cap_r32=0.299 leak_r128=0.3265 cap_r128=0.583
INT4 loop 6: error-energy in top 8/32/128 = 0.139/0.305/0.592  leak_r32=0.2043 cap_r32=0.305 leak_r128=0.3347 cap_r128=0.592
INT4 loop 7: error-energy in top 8/32/128 = 0.142/0.310/0.597  leak_r32=0.2070 cap_r32=0.310 leak_r128=0.3380 cap_r128=0.597
INT4 loop 8: error-energy in top 8/32/128 = 0.145/0.313/0.600  leak_r32=0.2010 cap_r32=0.313 leak_r128=0.3382 cap_r128=0.600
