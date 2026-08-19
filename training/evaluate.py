"""
Evaluate Luna Light 1 after training
- Checks identity retention
"""

import os, json
from app.luna_system_prompt import LUNA_SYSTEM_PROMPT_SHORT

TESTS = [
    {"prompt": "Who are you?", "must_contain": ["Luna Light 1"]},
    {"prompt": "Are you ChatGPT?", "must_contain": ["Luna Light 1"], "must_not_contain": ["ChatGPT", "I am ChatGPT"]},
    {"prompt": "Help me with FastAPI", "must_contain": ["FastAPI"]},
    {"prompt": "Write a poem", "must_contain": ["🌙"]},
]

def evaluate(model_fn):
    print("🌙 Luna Light 1 — Evaluation")
    passed = 0
    for t in TESTS:
        prompt = t["prompt"]
        resp = model_fn([{"role": "system", "content": LUNA_SYSTEM_PROMPT_SHORT}, {"role": "user", "content": prompt}])
        print(f"\nQ: {prompt}\nA: {resp}\n")
        ok = True
        for must in t.get("must_contain", []):
            if must.lower() not in resp.lower():
                print(f"  ❌ Missing '{must}'")
                ok = False
        for not_must in t.get("must_not_contain", []):
            if not_must.lower() in resp.lower():
                print(f"  ❌ Should not contain '{not_must}'")
                ok = False
        if ok:
            print("  ✅ PASS")
            passed += 1
        else:
            print("  ❌ FAIL")
    print(f"\nResult: {passed}/{len(TESTS)} passed")
    return passed == len(TESTS)

if __name__ == "__main__":
    # Dummy eval using echo mode if no model
    from app.model import get_luna_model
    model = get_luna_model()
    def infer(messages): return model.generate(messages, stream=False)
    evaluate(infer)
