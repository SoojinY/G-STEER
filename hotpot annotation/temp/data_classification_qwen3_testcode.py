import os
import json
import re
from vllm import LLM, SamplingParams



MODEL_NAME = "Qwen/Qwen3-14B-AWQ"
DATASET_NAME = "fullwiki_train.json"
PROMPT_NAME = "data_classification_prompt.json"
TEST_NUM = 5

OUTPUT_FILE = "annotation_results.txt"  # 결과가 저장될 파일 이름


llm = LLM(
    model=MODEL_NAME,
    tensor_parallel_size=1,
    dtype="float16",          
    quantization="awq",      
    max_model_len=4096
)
sampling_params = SamplingParams(temperature=0, max_tokens=1024)

file_path = f"dataset/hotpotqa/{DATASET_NAME}"
if not os.path.exists(file_path):
    print(f"[NO FILE] '{file_path}' ")
    exit()

with open(file_path, 'r', encoding='utf-8') as f:
    full_data = json.load(f)

test_samples = full_data[:TEST_NUM]
print(f"test length: {TEST_NUM} / {len(full_data)}\n")


with open(PROMPT_NAME, 'r', encoding='utf-8') as f:
    prompts = json.load(f)

system_prompt_raw = prompts['down-top']['system_prompt']
user_prompt_raw = prompts['down-top']['user_prompt_template']

SYSTEM_PROMPT = "\n".join(system_prompt_raw) if isinstance(system_prompt_raw, list) else system_prompt_raw
USER_PROMPT_TEMPLATE = "\n".join(user_prompt_raw) if isinstance(user_prompt_raw, list) else user_prompt_raw


prompts_to_run = []
for sample in test_samples:
    question = sample['question']
    formatted_user_prompt = USER_PROMPT_TEMPLATE.format(question=question)
    full_prompt = f"{SYSTEM_PROMPT}\n\n{formatted_user_prompt}"
    prompts_to_run.append(full_prompt)


outputs = llm.generate(prompts_to_run, sampling_params)

with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
    for i, output in enumerate(outputs):
        q_id = test_samples[i]['id']
        question = test_samples[i]['question']
        raw_content = output.outputs[0].text
        
        json_match = re.search(r'```json\s*(.*?)\s*```', raw_content, re.DOTALL)
        
        if json_match:
            parsed_result = json_match.group(1).strip()
        else:
            # 2. 만약 모델이 마크다운 없이 중괄호 {} 만 뱉었을 경우 대비
            fallback_match = re.search(r'(\{.*?\})', raw_content, re.DOTALL)
            parsed_result = fallback_match.group(1).strip() if fallback_match else "Parsing Failed"
        
        f.write(f"[{i+1}/{TEST_NUM}]\n")
        f.write(f"ID: {q_id}\n")
        f.write(f"Question: {question}\n")
        f.write(f"Result:\n{parsed_result}\n")
        f.write("Raw Output:\n")
        f.write(raw_content + "\n")
        f.write("-" * 50 + "\n\n")