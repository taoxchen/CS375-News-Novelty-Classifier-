from cur_best_prompt import PROMPTS as cur_best_prompt 
from prompts_presentation import PROMPTS as presentation_prompts
from qwen_benchmark_vllm import run


if __name__ == "__main__":
    IDs = [
        "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "/shared/cp15/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots/81a287ca484a5e71148f5beb7f367bb5286d70f9"
    ]

    run(IDs[2], "dev", presentation_prompts)
    run(IDs[2], "test", presentation_prompts)

    for model in IDs:
        run(model, "dev", cur_best_prompt)
        run(model, "test", cur_best_prompt)    

