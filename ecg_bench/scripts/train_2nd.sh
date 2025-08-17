#!/usr/bin/env bash
# ------------------- CONFIGURABLE LISTS -------------------
encoders=("encoderfree")
encoders_checkpoints=()
llms=("llama-3.2-1b-instruct")
datasets=("ecg-qa-ptbxl-250-1250") # add more datasets here
# ----------------------------------------------------------

for data in "${datasets[@]}"; do
    for llm in "${llms[@]}"; do
        for i in "${!encoders[@]}"; do
            encoder="${encoders[$i]}"
            
            # Get the corresponding checkpoint for this encoder
            if [ $i -lt ${#encoders_checkpoints[@]} ]; then
                encoder_checkpoint="${encoders_checkpoints[$i]}"
                checkpoint_path="./runs/ecg-qa_mimic-iv-ecg_mapped_1250/0/$encoder_checkpoint"
            else
                # For encoders without specified checkpoints (siglip, clip, vit)
                # you might want to use a default path or skip the checkpoint parameter
                checkpoint_path=""
            fi
            
            echo "Running with encoder: $encoder, checkpoint: $encoder_checkpoint"
            
            python main.py \
                --data="$data" \
                --model="${encoder}_${llm}" \
                --dis \
                --gpus=0,1 \
                --train=second \
                --ref_global_bs=16 \
                --batch_size=8 \
                --seg_len=1250 \
                --epochs=1 \
                --peft \
                --instance_normalize \
                --pad_to_max=1024 \
                --attn_implementation=flash_attention_2 \
                --system_prompt=./data/system_prompt_e2e.txt \
                $([ -n "$checkpoint_path" ] && echo "--encoder_checkpoint=$checkpoint_path") \
                --log
        done
    done
done