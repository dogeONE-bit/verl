# On-Policy Distillation

This trainer jointly trains a student model with policy-gradient on-policy rollouts and a distillation loss against a frozen teacher model served by a separate Ray cluster. Compared to pure SFT from teacher generations, on-policy distillation typically closes more of the teacher/student gap at the same compute budget.

## Canonical Scripts

| Script                          | Teachers | Modality   | Infer | Train    | Platform |
|---------------------------------|----------|------------|-------|----------|----------|
| `run_qwen3_8b_fsdp.sh`          | single   | text       | vLLM  | FSDP     | NVIDIA   |
| `run_qwen3_8b_megatron.sh`      | single   | text       | vLLM  | Megatron | NVIDIA   |
| `run_qwen3_vl_8b_fsdp.sh`       | single   | VL         | vLLM  | FSDP     | NVIDIA   |
| `run_qwen3_8b_mopd_fsdp.sh`     | multi    | text + VL  | vLLM  | FSDP     | NVIDIA   |

Override `STUDENT_MODEL` and `TEACHER_MODEL` via env vars to swap model pairs in
the single-teacher scripts. The MOPD script exposes per-teacher overrides.

## Key Flags

- `distillation.enabled=True`
- `distillation.teacher_models.teacher_model.model_path=<HF path>` (single-teacher)
- `+distillation.teacher_models.<name>.{key,model_path,num_replicas,inference.*}` (multi-teacher)
- `distillation.distillation_loss.loss_mode={k1, k3, forward_kl_topk, forward_kl_topk_tail, ...}`
- `distillation.distillation_loss.use_policy_gradient=True|False`
- `distillation.distillation_loss.topk=64`

For non-fused FSDP or VeOmni training, use `++distillation.distillation_loss.use_chunked_topk=True`
with `forward_kl_topk` or `forward_kl_topk_tail`. For the latter, keep
`distillation.distillation_loss.log_prob_min_clamp=null`. The selected log probabilities stay in FP32.
With both `use_task_rewards=False` and `use_policy_gradient=False`, backward recomputes the
log probabilities from the student logits. Set `++distillation.distillation_loss.chunked_topk_chunk_size=1024`
to reduce the temporary workspace to chunks of 1024 packed tokens. The original logits and their gradients
still span the full vocabulary. When the policy loss also uses those logits, the chunks are retained
for backward because the policy can overwrite the logits.
