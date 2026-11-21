import numpy as np
import os
import json
import time
from google import genai
from tqdm import tqdm

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

data_path = '/Users/iyounpyo/Documents/4학년/유학/컨택/UIUC/New project/text_based_agent/data_generation/nuscale_transient_10k.npz'
data = np.load(data_path)

output_file = "nuscale_analysis_results.json"

processed_ids = set()
all_results = []

if os.path.exists(output_file):
    with open(output_file, 'r', encoding='utf-8') as f:
        try:
            all_results = json.load(f)
            processed_ids = {item['id'] for item in all_results}
        except json.JSONDecodeError:
            all_results = []

total_indices = list(range(10000))
remaining_indices = [idx for idx in total_indices if idx not in processed_ids]
pbar = tqdm(
    remaining_indices, 
    desc="☢️ Building Physical AI Dataset", 
    unit="sample",
    initial=len(processed_ids), # 진행바의 시작 지점을 이미 완료된 개수로 설정
    total=10000                 # 전체 길이는 10,000으로 표시
)
for idx in pbar:

    pbar.set_postfix(sample_id=idx)

    times = data['times']
    inputs = data['inputs'][idx]
    power = data['power'][idx]
    T_fuel = data['T_fuel'][idx]
    T_cool = data['T_cool'][idx]

    # 해상도는 소수점 2자리 유지
    P_list = np.round(power, 2).tolist()
    Tf_list = np.round(T_fuel, 2).tolist()
    Tc_list = np.round(T_cool, 2).tolist()

    rho = inputs[0]
    dur = inputs[1]

    # 프롬프트: 1% 룰을 절대적 기준으로 명시
    prompt = f"""You are a Nuclear Reactor Control Advisor. Analyze the data and provide a concise report.

[Example 1: Large drop but stable tail]
Input: Power drops from 250MW to 150MW. At t=250s P=150.1, at t=300s P=150.0.
Trend: Power is STABILIZED (since the final change is < 1%).

[Example 2: Continuous drop]
Input: Power drops from 250MW to 150MW. At t=250s P=160.0, at t=300s P=150.0.
Trend: Power is DECREASING (since the final change is > 1%).

[Current Task Data]
- Target Points for Trend Analysis:
  * Power: t=250s ({P_list[-51]}), t=300s ({P_list[-1]})
  * T_fuel: t=250s ({Tf_list[-51]}), t=300s ({Tf_list[-1]})
  * T_cool: t=250s ({Tc_list[-51]}), t=300s ({Tc_list[-1]})
- Full Time-series:
  * Power: {P_list}
  * T_fuel: {Tf_list}
  * T_cool: {Tc_list}

[Safety Envelope]
- T_fuel < 400°C, T_cool < 343°C.

[Instruction]
1. Determine Trend based ONLY on the stability between t=250s and t=300s (<1% change).
2. Output ONLY the following sections.

[Parameters]
Reactivity: {inputs[0]*1e5:.1f} pcm
Duration: {inputs[1]:.1f} s
P_max: {np.max(power):.2f} MW
P_final: {power[-1]:.2f} MW
T_fuel_max: {np.max(T_fuel):.2f}°C
T_fuel_final: {T_fuel[-1]:.2f}°C
T_cool_max: {np.max(T_cool):.2f}°C
T_cool_min: {np.min(T_cool):.2f}°C

[Safety Check]
T_fuel_max: [SAFE/UNSAFE]
T_cool_max: [SAFE/UNSAFE]
T_cool_min: [NORMAL/LOW]
P_max: [NORMAL/OVERSHOOT]

[Trend]
Power: [STABILIZED/DECREASING/INCREASING]
T_fuel: [STABILIZED/DECREASING/INCREASING]
T_cool: [STABILIZED/DECREASING/INCREASING]

[Global Behavior]
[One short sentence summarizing the transient.]

[Assessment]
[SAFE AND APPROPRIATE / NOT ADVISABLE]
"""

    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt
        )
        
        new_result = {
            "id": idx,
            "input": {
                "reactivity_pcm": round(rho * 1e5, 2),
                "duration_s": round(dur, 2),
                "power_initial_MW": round(power[0], 2),
                "power_final_MW": round(power[-1], 2),
                "T_fuel_max_C": round(T_fuel.max(), 2),
                "T_cool_max_C": round(T_cool.max(), 2),
                "T_cool_min_C": round(T_cool.min(), 2)
            },
            "output": response.text.strip()
        }

        all_results.append(new_result)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        time.sleep(2)

    except Exception as e:
        tqdm.write(f"❌ Error at sample {idx}: {e}")
        time.sleep(2)

print("\nDataset generation finished.")