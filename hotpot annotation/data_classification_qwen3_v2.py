import os
import json
import re
from vllm import LLM, SamplingParams

MODEL_NAME = "Qwen/Qwen3-14B-AWQ"
PROMPT_NAME = "data_classification_prompt_v2.json"
DATASET_NAME = "fullwiki_train.json"
OUTPUT_FILE = "annotation_results_fullwiki_train_qwen_v2.jsonl" 
CHUNK_SIZE = 1000

PERSONA_MAP = {
    ("General", "Fact-Seeker", "Informed"): "P1",
    ("General", "Fact-Seeker", "Uninformed"): "P2",
    ("General", "Analyzer", "Informed"): "P3",
    ("General", "Analyzer", "Uninformed"): "P4",
    ("Specialist", "Fact-Seeker", "Informed"): "P5",
    ("Specialist", "Fact-Seeker", "Uninformed"): "P6",
    ("Specialist", "Analyzer", "Informed"): "P7",
    ("Specialist", "Analyzer", "Uninformed"): "P8"
}

# AWQ 양자화 모델에 맞춘 vLLM 세팅
llm = LLM(
    model=MODEL_NAME,
    tensor_parallel_size=2,
    gpu_memory_utilization=0.8,
    dtype="float16",
    quantization="awq",
    max_model_len=4096,
    disable_log_stats=True # 로그 비활성화
)
sampling_params = SamplingParams(temperature=0, max_tokens=1024)

file_path = f"dataset/hotpotqa/{DATASET_NAME}"
if not os.path.exists(file_path):
    print(f"[NO FILE] '{file_path}' ")
    exit()

with open(file_path, 'r', encoding='utf-8') as f:
    full_data = json.load(f)

processed_count = 0
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
        processed_count = sum(1 for _ in f)

total_data_len = len(full_data)
if processed_count >= total_data_len:
    print("All data already processed!")
    exit()

data_to_process = full_data[processed_count:]
print(f"Resuming from index {processed_count}. Remaining: {len(data_to_process)} / {total_data_len}\n")

with open(PROMPT_NAME, 'r', encoding='utf-8') as f:
    prompts = json.load(f)

system_prompt_raw = prompts['down-top']['system_prompt']
user_prompt_raw = prompts['down-top']['user_prompt_template']

SYSTEM_PROMPT = "\n".join(system_prompt_raw) if isinstance(system_prompt_raw, list) else system_prompt_raw
USER_PROMPT_TEMPLATE = "\n".join(user_prompt_raw) if isinstance(user_prompt_raw, list) else user_prompt_raw

for i in range(0, len(data_to_process), CHUNK_SIZE):
    chunk = data_to_process[i:i + CHUNK_SIZE]
    
    prompts_to_run = []
    for sample in chunk:
        question = sample['question']
        formatted_user_prompt = USER_PROMPT_TEMPLATE.format(question=question)
        full_prompt = f"{SYSTEM_PROMPT}\n\n{formatted_user_prompt}"
        prompts_to_run.append(full_prompt)

    current_batch_start = processed_count + i
    current_batch_end = current_batch_start + len(chunk)
    print(f"Processing Batch: {current_batch_start + 1} ~ {current_batch_end}")

    outputs = llm.generate(prompts_to_run, sampling_params)

    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for j, output in enumerate(outputs):
            q_id = chunk[j]['id']
            question = chunk[j]['question']
            raw_content = output.outputs[0].text
            
            # Qwen3가 <think> 태그를 쓸 경우를 대비해 안전하게 제거
            clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
            
            json_matches = re.findall(r'```json\s*(.*?)\s*```', clean_content, re.DOTALL)
            
            if json_matches:
                # 리스트의 맨 마지막 요소([-1])를 선택하면 예시가 아닌 진짜 정답을 가져옴
                parsed_str = json_matches[-1].strip()
            else:
                # 중괄호만 있는 경우도 마찬가지로 모든 매치를 찾아서 마지막 것을 선택
                fallback_matches = re.findall(r'(\{.*?\})', clean_content, re.DOTALL)
                parsed_str = fallback_matches[-1].strip() if fallback_matches else None
            result_data = None
            assigned_persona = "Unknown"
            
            try:
                if parsed_str:
                    result_data = json.loads(parsed_str)
                    
                    if isinstance(result_data, dict):
                        # 리스트, 딕셔너리, 문자열 모두 대응하는 만능 정제 함수
                        def clean_val(k):
                            v = result_data.get(k, "")
                            
                            # 1. 만약 값이 리스트라면: ["General"] -> "General"
                            if isinstance(v, list):
                                v = v[0] if v else ""
                            
                            # 2. 만약 값이 또 딕셔너리라면: {"value": "General"} -> "General"
                            # 딕셔너리일 경우 가장 첫 번째 벨류(value)를 가져오도록 설계함
                            elif isinstance(v, dict):
                                v = list(v.values())[0] if v else ""
                            
                            # 3. 최종적으로 문자열로 변환 후 공백 제거
                            return str(v).strip()

                        ent = clean_val("Entity Specificity")
                        inq = clean_val("Inquiry Complexity")
                        gap = clean_val("Knowledge Gap Type")
                        
                        # 정제된 값으로 페르소나 매핑 (못 찾으면 Unknown)
                        assigned_persona = PERSONA_MAP.get((ent, inq, gap), "Unknown")
                    else:
                        assigned_persona = "Unknown"
                else:
                    result_data = {"error": "No JSON found"}
                    assigned_persona = "Unknown"

            except (json.JSONDecodeError, AttributeError, KeyError, IndexError):
                result_data = {"error": "Invalid JSON format", "raw_parsed": parsed_str}
                print(f"Error parsing JSON for question ID [{q_id}]: \n{result_data['raw_parsed']}\n")
                assigned_persona = "Unknown"
            
            save_record = {
                "id": q_id,
                "question": question,
                "result": result_data,
                "persona": assigned_persona,
                "raw_output": raw_content
            }
            
            f.write(json.dumps(save_record, ensure_ascii=False) + "\n")

print(f"\nData processing complete! >> {OUTPUT_FILE}")
