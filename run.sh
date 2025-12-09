set -x
WORK_DIR=/home/yyk/yyk03/lmy/verl
WORK_DIR=`pwd`
CKPT_PATH=/home/yyk/yyk03/lmy/midtraining/qwen3-4b-thinking-2507-CPT-FAS-33682-17587
#SFT_MODEL_PATH=/home/yyk/yyk03/lmy/midtraining/qwen3-4b-thinking-2507-midtraining-reasoning-action/global_step_2150
#SFT_MODEL_PATH=/home/yyk/yyk03/lmy/midtraining/qwen3-4b-thinking-2507-CPT-FAS-58692-17587/global_step_9532
SFT_MODEL_PATH=/home/yyk/yyk03/lmy/models/Qwen3-4B-Thinking-2507

export PROJECT_NAME=qwen3-4b-thinking-2507-CPT-FAS-33682-17587
export EXPERIMENT_NAME=qwen3-4b-thinking-2507-FAS

#TRAIN_FILES="/home/yyk/yyk03/lmy/planning.parquet"
#TRAIN_FILES="/home/yyk/yyk03/lmy/reasoning.parquet"
#TRAIN_FILES="/home/yyk/yyk03/lmy/deepdive_tongyidpr_qwentemplate.parquet"
TRAIN_FILES="/home/yyk/yyk03/lmy/FAS_data_33682_17587.parquet"

VAL_FILES="/home/yyk/yyk03/lmy/val_planning.parquet"
#VAL_FILES="/home/yyk/yyk03/lmy/val_reasoning.parquet"


# For async rollout mode, dataset should return raw chat.
rollout_mode="sync"
if [ "$rollout_mode" = "async" ]; then
    return_raw_chat="True"
    chat_scheduler=examples.ppo_trainer.naive_chat_scheduler.NaiveChatCompletionScheduler
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nnodes=1 --nproc_per_node=8 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="[$TRAIN_FILES]" \
    data.val_files="[$VAL_FILES]" \
    data.max_length=32000 \
    data.truncation=left \
    data.train_batch_size=32 \
    data.micro_batch_size_per_gpu=1 \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.tools_key=null \
    data.micro_batch_size=1 \
    optim.lr=1.5e-5 \
    model.partial_pretrain=$SFT_MODEL_PATH \
    model.trust_remote_code=true \
    model.strategy=fsdp2 \
    model.fsdp_config.model_dtype=bf16 \
    model.enable_gradient_checkpointing=True \
    trainer.default_local_dir=$CKPT_PATH \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.logger=['console','tensorboard'] \
    trainer.total_epochs=4 \
    trainer.default_hdfs_dir=null $@ \
    trainer.save_freq=50 \
    ulysses_sequence_parallel_size=1 \
    use_remove_padding=true $@