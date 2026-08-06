# Example Data Schemas

These files are small anonymized representatives derived from the experiment schemas. They are intended for local validation, not for full benchmark reproduction.

- `coverage/targets/*.json`: valid elicitation target files with `instance_id`, task metadata, and `elicitation_targets`.
- `coverage/user_needs/gsteer_sample_user_needs.jsonl`: cached user-need extraction rows with `instance_id`, `refined_query`, and `user_needs`.
- `coverage/cached_matches/*.csv`: cached similarity rows used to validate metric computation without downloading embedding models.
- `inference/gsteer_cached_rollout.jsonl`: cached G-STEER rollout outputs for the mock inference path.
