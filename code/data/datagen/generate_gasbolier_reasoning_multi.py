"""
generate_gasbolier_reasoning.py
Gemini 기반 가스 보일러 reasoning 생성 (Åström-Bell 160MW Drum Boiler).
역문제: 목표 MW → 필요한 연료/급수 유량 추론

Input: boiler_power_dataset.csv (PyXSteam 시뮬레이션 결과, 성공 케이스만)
Output: boiler_reasoning_augmented.json (SFT 학습용)
"""

import os
import csv
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from google import genai
from dotenv import load_dotenv

load_dotenv()

# ——— Config ———
INPUT_CSV = "./boiler_power_dataset.csv"
OUTPUT_JSON = "./boiler_reasoning_augmented.json"
MODEL = "gemini-3-flash-preview"
SLEEP_BETWEEN = 0.05  # rate limit
WORKERS = 10           # concurrent requests

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))


def load_csv(path):
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "success":
                rows.append(row)
    return rows


def load_progress(path):
    if not Path(path).exists():
        return [], set()
    with open(path, "r") as f:
        data = json.load(f)
    done_ids = {item["idx"] for item in data}
    return data, done_ids


def generate_reasoning(row):
    prompt = f"""You are a senior power plant operator controlling an Åström-Bell 160MW Drum Boiler. Your task is to solve an inverse mapping problem: given a desired electrical power output, determine the required Fuel Flow and Feedwater Flow.

[Target]
- Desired Electrical Power Output: {row['Output_Electrical_Power_MW']} MW

[Boiler Operating Constraints]
- Steam Pressure: 130 bar (fixed)
- Feedwater Inlet Temperature: 250 °C (fixed, after economizers)
- Fuel: Natural Gas (CH₄), LHV = 50 MJ/kg
- Boiler Thermal Efficiency: 90%
- Turbine Isentropic Efficiency: 85%
- Generator Efficiency: 98%
- Condenser Pressure: 0.05 bar

[Task]
Provide a straightforward, practical reasoning (3~4 sentences) that determines the required Fuel Flow and Feedwater Flow rates to achieve {row['Output_Electrical_Power_MW']} MW.
Explain intuitively:
1. How much thermal energy (MW) is needed from fuel combustion to produce {row['Output_Electrical_Power_MW']} MW of electricity, back-calculating through generator and turbine efficiencies
2. How to choose the fuel flow rate from the required thermal input (using LHV and boiler efficiency)
3. How the feedwater flow rate is chosen to maintain safe superheated steam conditions while delivering the target power

Conclude by stating the exact required operating parameters.

Please format exactly as follows:
[Reasoning]
<your easy-to-understand reasoning here>

[Required Parameters]
Fuel Flow: {row['Input_Fuel_Flow_kg_s']} kg/s
Feedwater Flow: {row['Input_Feedwater_Flow_kg_s']} kg/s
"""

    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text


def process_row(row):
    """Worker function — returns result dict or None."""
    idx = int(row["idx"])
    try:
        text = generate_reasoning(row)
        return {
            "idx": idx,
            "Input_Fuel_Flow_kg_s": float(row["Input_Fuel_Flow_kg_s"]),
            "Input_Feedwater_Flow_kg_s": float(row["Input_Feedwater_Flow_kg_s"]),
            "Output_Steam_Temp_C": float(row["Output_Steam_Temp_C"]),
            "Output_Electrical_Power_MW": float(row["Output_Electrical_Power_MW"]),
            "Plant_Efficiency": float(row["Plant_Efficiency"]),
            "reasoning": text,
        }
    except Exception as e:
        return None, idx, str(e)


def main():
    print("=" * 60)
    print("  Boiler Reasoning Generation (Gemini)")
    print("  Åström-Bell 160MW Drum Boiler Benchmark")
    print(f"  Workers: {WORKERS}")
    print("=" * 60)

    rows = load_csv(INPUT_CSV)
    print(f"  Loaded {len(rows)} successful samples from {INPUT_CSV}")

    results, done_ids = load_progress(OUTPUT_JSON)
    remaining = [r for r in rows if int(r["idx"]) not in done_ids]
    print(f"  Already done: {len(done_ids)}, Remaining: {len(remaining)}")

    if not remaining:
        print("  All done!")
        return

    pbar = tqdm(remaining, desc="Boiler reasoning", unit="sample")

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(process_row, row): row for row in remaining}

        for future in as_completed(futures):
            result = future.result()

            if isinstance(result, dict):
                results.append(result)
                # Save every time
                with open(OUTPUT_JSON, "w") as f:
                    json.dump(results, f, indent=2)
            else:
                _, idx, err = result
                tqdm.write(f"  [ERROR] idx={idx}: {err}")

            pbar.update(1)

    pbar.close()

    print(f"\n  Saved {len(results)} samples to {OUTPUT_JSON}")
    print("=" * 60)


if __name__ == "__main__":
    main()