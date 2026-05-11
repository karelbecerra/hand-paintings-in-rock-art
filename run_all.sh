#!/bin/bash

# Run hand_mask_b3_all
#echo "Run hand_mask_b3_all"
#./multi_train.sh hand_mask_b3_all 1 10 > hand_mask_b3_all.out 2>&1

# Run hand_mask_b3_no_infants
#echo "Run hand_mask_b3_no_infants"
#./multi_train.sh hand_mask_b3_no_infants 1 10 > hand_mask_b3_no_infants.out 2>&1

# Run hand_mask_b3_teens
#echo "Run hand_mask_b3_teens"
#./multi_train.sh hand_mask_b3_teens 1 10 > hand_mask_b3_teens.out 2>&1

# Run mobilevit_s_all
echo "Run mobilevit_s_all"
./multi_train.sh mobilevit_s_all 1 10 > mobilevit_s_all.out 2>&1

# Run mobilevit_s_no_infants
#echo "Run mobilevit_s_no_infants"
#./multi_train.sh mobilevit_s_no_infants 1 10 > mobilevit_s_no_infants.out 2>&1

# Run mobilevit_s_all
#echo "Run mobilevit_s_teens"
#./multi_train.sh mobilevit_s_teens 1 10 > mobilevit_s_teens.out 2>&1

# Run mobilevitv2_150_all
#echo "Run mobilevitv2_150_all"
#./multi_train.sh mobilevitv2_150_all 1 10 > mobilevitv2_150_all.out 2>&1

# Run mobilevit_s_no_infants
#echo "Run mobilevitv2_150_no_infants"
#./multi_train.sh mobilevitv2_150_no_infants 1 10 > mobilevitv2_150_no_infants.out 2>&1
