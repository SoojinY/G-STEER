# User-DR

이 저장소는 IntentRL/User-DR 실험에 필요한 코드, 프롬프트 템플릿,
실행 스크립트를 담고 있습니다. 주요 목적은 elicitation target을 검증하고,
검증된 target으로 Intent Elicitation Graph(IEG)를 구축하는 것입니다.

생성된 데이터셋, 캐시, 로그, 대용량 결과물은 저장소에 포함하지 않는 것을
기본 원칙으로 합니다.

## Version 1 Pipeline

Version 1은 생성된 elicitation target 후보를 기존 validation 프롬프트로
검증한 뒤, `KEEP`된 target을 사용해 IEG를 구축합니다.

- Validation prompt: `prompts/1_elicitation_target_validation.jinja2`
- Graph prompt: `prompts/2_intent_elicitation_graph_construction.jinja2`
- GPT validation output 예시 경로: `data/elicitation_target_valid_gpt`
- Graph output 예시 경로: `data/intent_elicitation_graph_2`

v1 validation은 상대적으로 엄격한 `KEEP` / `DISCARD` 필터링에 초점을 둡니다.
또한 graph construction 단계에서 graph 구조를 만들면서 node-level
`is_essential` 값을 판단할 수 있습니다.

실행 예시:

```bash
bash scripts/run_elicitation_target_generation_validation_gpt.sh
bash scripts/run_intent_elicitation_graph.sh
```

## Version 2 Pipeline

Version 2는 target을 새로 생성하지 않고, 이미 생성된 elicitation target 파일을
다시 validation하는 방식입니다. 더 완화된 validation 프롬프트를 사용하며,
graph construction 전에 validation 단계에서 `is_essential`을 함께 판단합니다.

- Revalidation code: `codes/elicitation_target_revalidation_v2.py`
- Revalidation prompt: `prompts/1_elicitation_target_validation_v2.jinja2`
- Revalidation output: `data/elicitation_target_valid_gpt_v2`
- Graph code: `codes/build_intent_elicitation_graph_v2.py`
- Graph prompt: `prompts/2_intent_elicitation_graph_construction_v2.jinja2`
- Graph output: `data/intent_elicitation_graph_v2`

v2 graph builder는 `data/elicitation_target_valid_gpt_v2`에 저장된
`validation.is_essential` 값을 읽어 graph prompt input에 넣습니다. 저장되는
graph node에도 같은 값을 그대로 복사합니다. 즉, graph model은
`is_essential`을 다시 판단하지 않고 graph 구조인 `id`, `can_activate_late`,
`next_node_ids`만 예측합니다.

### V2 Revalidation 실행

GPT:

```bash
export OPENAI_API_KEY="..."
bash scripts/run_elicitation_target_revalidation_v2_gpt.sh
```

Qwen:

```bash
bash scripts/run_elicitation_target_revalidation_v2_qwen.sh
```

자주 쓰는 override 예시:

```bash
SAMPLE_K=10 bash scripts/run_elicitation_target_revalidation_v2_gpt.sh --overwrite
SAMPLE_K=10 bash scripts/run_elicitation_target_revalidation_v2_qwen.sh --overwrite
```

validation temperature 기본값은 GPT와 Qwen 모두 `0.0`입니다.

### V2 Graph Construction 실행

GPT:

```bash
export OPENAI_API_KEY="..."
bash scripts/run_intent_elicitation_graph_v2_gpt.sh
```

Qwen:

```bash
bash scripts/run_intent_elicitation_graph_v2_qwen.sh
```

자주 쓰는 override 예시:

```bash
SAMPLE_K=10 bash scripts/run_intent_elicitation_graph_v2_gpt.sh --overwrite
SAMPLE_K=10 bash scripts/run_intent_elicitation_graph_v2_qwen.sh --overwrite
```

## 빠른 확인

bytecode를 생성하지 않고 문법만 확인하려면 다음을 실행합니다.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m py_compile \
  codes/elicitation_target_revalidation_v2.py \
  codes/build_intent_elicitation_graph_v2.py
```

v2 revalidation 실행 후에는 각 target의 `validation` 객체 안에
`is_essential`이 있어야 합니다. v2 graph 실행 후에는 각 graph node가
`id`, `is_essential`, `can_activate_late`, `next_node_ids`를 포함해야 합니다.
