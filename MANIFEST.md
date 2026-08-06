# G-STEER Reproducibility Manifest

| Pipeline item | Script | Config | Inputs | Outputs | Resources | Tier |
|---|---|---|---|---|---|---|
| Target and graph preparation | `scripts/prepare_targets.sh all` | `prompts/1_elicitation_target_validation.jinja2`, `prompts/2_intent_elicitation_graph_construction.jinja2`; trajectory args in script env | initial target JSON files | valid target JSON files, IEG JSON files, trajectory JSON files | API access + CPU | API-dependent |
| Persona cards | `scripts/build_training_data.sh persona` | `prompts/5_1_user_persona_per_instance.jinja2` | valid targets, PDR-Bench personas | persona JSONL | API access | API-dependent |
| Offline target rendering | `scripts/build_training_data.sh render` | `prompts/3-1_offline_train_data_rendering.jinja2` | valid targets | rendered target/value rows | GPU or model endpoint | model-dependent |
| Offline memory construction | `scripts/build_training_data.sh memory` | `prompts/3-4_offline_user_memory.jinja2` | rendered target/value rows | user memory JSONL | API access | API-dependent |
| SFT rollout generation | `scripts/build_training_data.sh rollouts` | `prompts/3-2_offline_train_data_reasoning.jinja2`, `prompts/3-3_offline_train_data_stop.jinja2` | trajectories, targets, renderings | SFT reasoning rollouts | GPU | model-dependent |
| Slot-memory index construction | `scripts/build_training_data.sh slot-memory` | script defaults | SFT rollouts, trajectories, renderings | per-user slot-memory JSONL and FAISS indexes | CPU + embedding model | model-dependent |
| SFT input construction | `scripts/build_training_data.sh sft-input` | script defaults | rollouts, trajectories, targets, memory, FAISS | SFT JSONL | CPU + embedding model | model-dependent |
| Full training-data pipeline | `scripts/build_training_data.sh all` | all retained data prompts | valid targets, PDR-Bench personas, trajectories | persona, renderings, memory, rollouts, slot-memory, SFT input | API access + GPU | API-dependent |
| G-STEER SFT training | `scripts/train_sft.sh all` | `configs/gsteer_sft.json` | SFT JSONL, `Qwen/Qwen3-8B`, combined test split for train/test exclusion | epoch1 and epoch2 SFT LoRA adapters | GPU | model-dependent |
| G-STEER GRPO slot-agent training | `scripts/train_grpo.sh epoch2` | `configs/gsteer_grpo.json` | SFT adapter, targets, online memory state, combined test split for train/test exclusion | final GRPO LoRA adapter | GPU + simulator endpoint | model-dependent |
| G-STEER inference | `scripts/infer.sh` | `configs/gsteer_inference.json` | released or retrained adapter weights, prompts, memory index, combined test split | rollout JSONL | GPU + simulator endpoint | model-dependent |
| Multi-adapter online-state inference | `scripts/infer_online_states.sh` | script env selectors | SFT/GRPO adapters and online memory states | rollout JSONL files | GPU + simulator endpoint | model-dependent |
| User-need extraction | `scripts/evaluate_coverage.sh extract-needs` | `prompts/7_user_need_elicit.jinja2` | rollout JSONL | user-need JSONL | API access | API-dependent |
| Precision/Recall/F1/WCov/E-WCov | `scripts/evaluate_coverage.sh cached` or `scripts/evaluate_coverage.sh embed` | `configs/coverage_eval.json` | cached matches, or user needs + targets | metric CSVs and threshold summary | CPU, optional embedding model | local/model-dependent |
| Local package validation | `scripts/validate_package.sh` | cached fixtures | examples and cached rollouts | temporary local validation outputs | CPU | local |

The full PDR-Bench dataset is not bundled. Representative anonymized examples
are included under `examples/` for local validation.

PDR-Bench is available at:
https://huggingface.co/datasets/PersonalAILab/PersonalizedDeepResearchBench

The reported experiments used the union of the original development and test
IDs as the test set. The repository exposes this as a single
`splits/test_split_id_balanced.csv` manifest.

## Included Expected Outputs

- Coverage expected instance metrics:
  `examples/coverage/expected_metrics/metrics_by_instance.csv`
- Coverage expected file metrics:
  `examples/coverage/expected_metrics/metrics_by_file.csv`

## Model Artifact Note

The final PEFT LoRA adapter is included under
`models/gsteer-qwen3-8b-lora-slot-sft-grpo/` and tracked with Git LFS. The
`Qwen/Qwen3-8B` base model is not bundled. Generated checkpoints, model caches,
and retraining outputs are ignored by `.gitignore`.

Full retraining requires the external benchmark/persona inputs, initial
elicitation-target JSON files, API/model access for data construction, the
`Qwen/Qwen3-8B` base model, and GPU resources. Retrained adapters are written
under `balanced/adapter/` by default. Exact byte-identical weights are not
guaranteed across environments.
